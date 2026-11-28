"""EDGE TIER: gateway that runs the unified detection + classification pipeline on the live stream.

Why here: the features compare each sensor with the median prediction from its neighbours,
so the algorithm needs every sensor's reading at the same minute. A single node cannot see
its neighbours; the gateway in the room can, with no WAN round trip, and only has to send
small alert / summary messages upstream.

Pipeline per 30-minute step:
  1. commissioning: first N days of complete readings -> fit neighbour maps (sensor j -> sensor s)
  2. align streams by minute timestamp; drop duplicates / late / out-of-range readings;
     forward-fill short gaps and MARK them; windows with too many filled values -> "no_data"
  3. 60-min window per sensor -> 10 features -> XGBoost gate -> 4-class classifier
  4. event-based alerts (only on state change) + compact summary to the cloud
  5. accepts signed model updates from the cloud (verify, self-test, switch both models together,
     persist, keep previous version for rollback)

Durability: every aligned reading, decision and outgoing message is written to SQLite
(artifacts/live/edge.db). Outgoing messages wait in an outbox until the cloud broker
acknowledges them (QoS 1), so alerts survive a WAN outage or a gateway restart.
Commissioning state and the active model are restored after a restart.

Structure: EdgeCore (pure logic, unit-testable, no network) / Store (SQLite) /
ModelManager (models + OTA) / Gateway (MQTT wiring).
"""
import argparse, base64, csv, json, os, queue, sqlite3, time
from collections import deque
import numpy as np
import xgboost as xgb

from common import (pe, N_SENS, WIN, STRIDE, FS, CLASSES, NO_DATA, ART, LIVE, T_READING_SUB, T_DEV_STATUS_SUB,
                    T_ALERT, T_SUMMARY, T_STATUS, T_MODEL_OTA, T_OCC, T_TIME, FEATURE_NAMES, edge_window_features,
                    coefs_to_json, coefs_from_json, mqtt_client, parse_reading, BadPayload, label_name, RoomModel,
                    ota_key, ota_verify, sha256)

SUMMARY_EVERY = 4        # steps (= 2 hours)
MAX_LAG = 20             # minutes to wait for a lost reading before forward-filling
MAX_GAP = 90             # gap (minutes) after which the window is restarted instead of filled
FILL_LIMIT = 6           # max filled minutes per 60-min window before a sensor is "no_data"
KEEP_DAYS = 14           # local reading history kept in SQLite
COMMISSION_MAX_RES_STD = 1.0   # deg C: neighbour-map residual above this -> commissioning warning


# ====================================================================== storage
class Store:
    """Local durable storage on the gateway (SQLite file)."""

    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
        CREATE TABLE IF NOT EXISTS readings(t INTEGER PRIMARY KEY, vals TEXT, filled INTEGER);
        CREATE TABLE IF NOT EXISTS decisions(sid INTEGER, t INTEGER, pred INTEGER, p_attack REAL,
                                             device_sc INTEGER, infer_ms REAL, model TEXT, PRIMARY KEY(sid, t));
        CREATE TABLE IF NOT EXISTS outbox(id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT, payload TEXT,
                                          created REAL, sent INTEGER DEFAULT 0);
        """)

    def get(self, k, default=None):
        r = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return json.loads(r[0]) if r else default

    def set(self, k, v):
        self.db.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (k, json.dumps(v)))

    def add_reading(self, t, vals, mask):
        self.db.execute("INSERT OR REPLACE INTO readings VALUES(?,?,?)", (t, json.dumps(vals), mask))

    def readings_since(self, t0, complete_only=False):
        q = "SELECT t, vals, filled FROM readings WHERE t>=?" + (" AND filled=0" if complete_only else "") + " ORDER BY t"
        return [(t, json.loads(v), m) for t, v, m in self.db.execute(q, (t0,))]

    def prune(self, before_t):
        self.db.execute("DELETE FROM readings WHERE t<?", (before_t,))
        self.db.execute("DELETE FROM outbox WHERE sent=1 AND created<?", (time.time() - 86400,))

    def add_decisions(self, rows):
        self.db.executemany("INSERT OR REPLACE INTO decisions VALUES(?,?,?,?,?,?,?)", rows)

    def outbox_put(self, topic, payload):
        return self.db.execute("INSERT INTO outbox(topic,payload,created) VALUES(?,?,?)",
                               (topic, payload, time.time())).lastrowid

    def outbox_pending(self, limit=100, exclude=()):
        rows = self.db.execute("SELECT id, topic, payload FROM outbox WHERE sent=0 ORDER BY id LIMIT ?",
                               (limit + len(exclude),)).fetchall()
        return [r for r in rows if r[0] not in exclude][:limit]

    def outbox_mark_sent(self, oid):
        self.db.execute("UPDATE outbox SET sent=1 WHERE id=?", (oid,))

    def outbox_backlog(self):
        return self.db.execute("SELECT COUNT(*) FROM outbox WHERE sent=0").fetchone()[0]


# ====================================================================== models + OTA
def load_booster(path_or_bytes):
    b = xgb.Booster()
    b.load_model(bytearray(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else path_or_bytes)
    return b


def booster_selftest(gate, clf, selftest=None, n_feat=None):
    """Reject a model pair that cannot run on this gateway's features or that disagrees with the cloud's
    reference predictions (proves the package was deserialised exactly as trained)."""
    n_feat = n_feat or gate.num_features()
    if gate.num_features() != n_feat or clf.num_features() != n_feat:
        return False, f"model expects {gate.num_features()}/{clf.num_features()} features, need {n_feat}"
    X = (np.array(selftest["X"], dtype=float) if selftest
         else np.random.default_rng(0).normal(0, 0.5, (8, n_feat)))
    pg, pc = gate.inplace_predict(X), clf.inplace_predict(X)
    if pg.shape != (len(X),) or not np.all((pg >= 0) & (pg <= 1)):
        return False, f"gate output shape {pg.shape} / range invalid"
    if pc.shape != (len(X), 4) or not np.allclose(pc.sum(1), 1, atol=1e-3):
        return False, f"classifier output shape {pc.shape} invalid (need 4 class probabilities)"
    if selftest:
        if not (np.allclose(pg, selftest["gate"], atol=1e-4) and np.allclose(pc, selftest["clf"], atol=1e-4)):
            return False, "self-test predictions differ from the cloud's reference"
    return True, "ok"


class ModelManager:
    """Holds the active (gate, classifier) pair. Updates are all-or-nothing and persisted;
    the previous version is kept for rollback."""

    def __init__(self, store, lite=False, root=None, key=None, allow_unsigned=False, profile="sim"):
        self.store, self.key, self.allow_unsigned = store, key, allow_unsigned
        psfx = "" if profile == "sim" else f"_{profile}"
        meta = os.path.join(ART, f"edge_model_meta{psfx}.json")
        self.meta = json.load(open(meta)) if os.path.exists(meta) else {"mode": "pairwise", "n_features": 10}
        self.mode, self.n_feat = self.meta.get("mode", "pairwise"), self.meta.get("n_features", 10)
        self.root = root or os.path.join(ART, "edge_models" + psfx)
        os.makedirs(self.root, exist_ok=True)
        act = store.get("model_active")
        if act and self._load_dir(act):
            return
        sfx = psfx + ("_lite" if lite else "")
        self.gate = load_booster(os.path.join(ART, f"edge_gate{sfx}.ubj"))
        self.clf = load_booster(os.path.join(ART, f"edge_clf{sfx}.ubj"))
        self.version = f"v1{sfx}"

    def _load_dir(self, version):
        d = os.path.join(self.root, version)
        try:
            g, c = load_booster(os.path.join(d, "gate.ubj")), load_booster(os.path.join(d, "clf.ubj"))
        except Exception:
            return False
        if not booster_selftest(g, c, n_feat=self.n_feat)[0]:
            return False
        self.gate, self.clf, self.version = g, c, version
        return True

    def predict(self, F):
        pa = self.gate.inplace_predict(F)
        pred = np.zeros(len(F), dtype=int)
        conf = 1 - pa
        m = pa > 0.5
        if m.any():
            pc = self.clf.inplace_predict(F[m])
            pred[m] = pc.argmax(1) + 1
            conf[m] = pc.max(1)
        return pred, pa, conf

    def handle(self, payload):
        """Apply an OTA message. Returns (ok, message). Never leaves a half-updated model."""
        try:
            pkg = json.loads(payload)
        except ValueError:
            return False, "not JSON"
        if self.key is None and not self.allow_unsigned:
            return False, "no OTA key on this gateway; refusing unsigned update"
        if self.key is not None and not ota_verify(pkg, self.key):
            return False, "bad signature"
        seen = self.store.get("ota_nonces", [])
        if self.key is not None:
            if pkg.get("nonce") in seen:
                return False, "replayed package (nonce already used)"
            self.store.set("ota_nonces", (seen + [pkg.get("nonce")])[-200:])
        if pkg.get("action") == "rollback":
            return self.rollback()
        try:
            gb, cb = base64.b64decode(pkg["gate"]), base64.b64decode(pkg["clf"])
            ver = str(pkg["version"])
        except (KeyError, ValueError, TypeError) as e:
            return False, f"malformed package: {e}"
        if not ver.replace("_", "").replace("-", "").replace(".", "").isalnum():
            return False, "bad version name"
        if "sha256" in pkg and (sha256(gb) != pkg["sha256"]["gate"] or sha256(cb) != pkg["sha256"]["clf"]):
            return False, "checksum mismatch (corrupted transfer)"
        try:
            g, c = load_booster(gb), load_booster(cb)
        except Exception as e:
            return False, f"cannot load model: {str(e)[:80]}"
        ok, msg = booster_selftest(g, c, pkg.get("selftest"), self.n_feat)
        if not ok:
            return False, msg
        d = os.path.join(self.root, ver)
        os.makedirs(d, exist_ok=True)
        for name, b in (("gate.ubj", gb), ("clf.ubj", cb)):
            with open(os.path.join(d, name + ".tmp"), "wb") as f:
                f.write(b)
            os.replace(os.path.join(d, name + ".tmp"), os.path.join(d, name))
        prev = self.version
        self._persist_bundled(prev)
        self.gate, self.clf, self.version = g, c, ver          # switch both together
        self.store.set("model_history", (self.store.get("model_history", []) + [prev])[-5:])
        self.store.set("model_active", ver)
        return True, f"model updated {prev} -> {ver}"

    def _persist_bundled(self, ver):
        """Make sure the version we are leaving exists on disk so rollback can load it."""
        d = os.path.join(self.root, ver)
        if not os.path.exists(os.path.join(d, "clf.ubj")):
            os.makedirs(d, exist_ok=True)
            self.gate.save_model(os.path.join(d, "gate.ubj"))
            self.clf.save_model(os.path.join(d, "clf.ubj"))

    def rollback(self):
        hist = self.store.get("model_history", [])
        while hist:
            prev = hist.pop()
            cur = self.version
            if self._load_dir(prev):
                self.store.set("model_history", hist)
                self.store.set("model_active", prev)
                return True, f"rolled back {cur} -> {prev}"
        return False, "no previous model to roll back to"


# ====================================================================== core logic
class EdgeCore:
    """Alignment, commissioning, classification and alerting. No network: output goes to emit(topic, obj)."""

    def __init__(self, store, models, commission_min, emit, n=N_SENS, csv_path=None):
        self.store, self.models, self.C, self.emit, self.n = store, models, commission_min, emit, n
        self.pending = {}                 # t -> {sid: (value or None, q)}
        self.t_next = None                # next minute to finalise
        self.last_t = [None] * n          # newest timestamp seen per sensor (alive check)
        self.last_boot = [None] * n
        self.last_seq = [None] * n
        self.prev_row = None
        self.sc = [0] * n
        self.series = deque(maxlen=WIN)   # aligned rows (monitoring)
        self.fills = deque(maxlen=WIN)    # fill masks for those rows
        self.state = [0] * n
        self.stride = STRIDE              # decide every `stride` samples (CLI --stride)
        self.confirm = 1                  # alert only after `confirm` consecutive equal predictions (CLI --confirm)
        self.raw_hist = [[] for _ in range(n)]
        self.decisions = []
        self.infer_ms = deque(maxlen=200)
        self.period_s = None              # set for hardware runs: reading lag = arrival - slot start
        self.lag_ms = deque(maxlen=2000)
        self.steps = 0
        self.rows_done = 0
        self.stats = dict(msgs_in=0, bytes_in=0, msgs_out=0, bytes_out=0, filled=0, alerts=0, dup=0, late=0,
                          bad=0, sensor_err=0, lost_seq=0, reboots=0, gaps=0, no_data_windows=0)
        self.clock_warned = set()
        self.occ = {}                     # minute -> 1/0 from the PIR node (context only, not a model input)
        self.coefs = None
        self.comm_rows = []
        saved = store.get("room")
        self.noise_floor = models.meta.get("noise_floor")
        if saved:
            self.coefs = RoomModel.from_json(saved)
            if self.noise_floor:
                self.coefs.apply_floor(self.noise_floor)
        else:
            t_start = store.get("commission_start")
            if t_start is not None:      # resume commissioning after a restart
                self.comm_rows = [v for _, v, _ in store.readings_since(t_start, complete_only=True)][:self.C]
        self.csv = None
        if csv_path:
            new = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
            self.csv_f = open(csv_path, "a", newline="")
            self.csv = csv.writer(self.csv_f)
            if new:
                self.csv.writerow(["sid", "t_end", "pred", "p_attack", "device_sc", "infer_ms"])

    def occupancy(self, payload):
        try:
            d = json.loads(payload)
            self.occ[int(d["t"])] = int(d["occ"])
        except (ValueError, KeyError, TypeError):
            return
        if len(self.occ) > 3 * WIN:
            for k in sorted(self.occ)[:-2 * WIN]:
                del self.occ[k]

    def occupied_frac(self, t):
        """Share of the window's minutes with motion (None when no PIR data)."""
        p = self.period_s or 60                       # occupancy is keyed by clock minute; t is a sample slot
        m1, m2 = int((t - WIN + 1) * p // 60), int(t * p // 60)
        vals = [self.occ[k] for k in range(m1, m2 + 1) if k in self.occ]
        return round(sum(vals) / len(vals), 2) if vals else None

    @property
    def commissioned(self):
        return self.coefs is not None

    # ---------------- ingest ----------------
    def ingest(self, payload, topic=""):
        self.stats["msgs_in"] += 1
        self.stats["bytes_in"] += len(payload) + len(topic)
        try:
            r = parse_reading(payload, self.n)
        except BadPayload:
            self.stats["bad"] += 1
            return
        s, t = r["sid"], r["t"]
        if self.period_s:
            self.lag_ms.append((time.time() - t * self.period_s) * 1000)
        # reboot / lost-packet bookkeeping from (boot, seq)
        rebooted = self.last_boot[s] is not None and r["boot"] != self.last_boot[s]
        if rebooted:
            self.stats["reboots"] += 1
            self.emit(T_STATUS, {"event": "node_reboot", "sid": s, "t": t})
        elif self.last_seq[s] is not None and r["seq"] > self.last_seq[s] + 1:
            self.stats["lost_seq"] += r["seq"] - self.last_seq[s] - 1
        elif self.last_seq[s] is not None and r["seq"] < self.last_seq[s] and self.stats["lost_seq"] > 0:
            self.stats["lost_seq"] -= 1          # arrived out of order: it was counted as lost, it is not
        self.last_boot[s] = r["boot"]
        if rebooted or self.last_seq[s] is None or r["seq"] > self.last_seq[s]:
            self.last_seq[s] = r["seq"]
        if r["q"]:
            self.stats["sensor_err"] += 1
        self.sc[s] = r["sc"]

        if self.t_next is not None and t < self.t_next:
            self.stats["late"] += 1
            if self.t_next - t > MAX_GAP and s not in self.clock_warned:
                self.clock_warned.add(s)
                self.emit(T_STATUS, {"event": "clock_skew", "sid": s, "t": t, "expected": self.t_next})
            return
        slot = self.pending.setdefault(t, {})
        if s in slot:
            self.stats["dup"] += 1
            return
        slot[s] = (r["v"], r["q"])
        self.last_t[s] = t if self.last_t[s] is None else max(self.last_t[s], t)
        self._advance()

    def _frontier(self):
        """Second-newest sensor clock: one sensor with a broken clock cannot drag the gateway forward."""
        seen = sorted(x for x in self.last_t if x is not None)
        return seen[-2] if len(seen) >= 2 else (seen[-1] if seen and self.n == 1 else None)

    def _advance(self):
        if self.t_next is None:
            have = {s for slot in self.pending.values() for s in slot}
            if len(have) < self.n and max(self.pending) - min(self.pending) <= MAX_LAG:
                return
            self.t_next = min(self.pending)
        front = self._frontier()
        while front is not None:
            if front - self.t_next > MAX_GAP:                 # long outage: restart windows, don't invent data
                self.stats["gaps"] += 1
                self.emit(T_STATUS, {"event": "gap", "from": self.t_next, "to": front - MAX_LAG})
                self.t_next = min((k for k in self.pending if k >= front - MAX_LAG), default=front)
                for k in [k for k in self.pending if k < self.t_next]:
                    del self.pending[k]
                self.series.clear(); self.fills.clear(); self.prev_row = None
            slot = self.pending.get(self.t_next, {})
            if len(slot) < self.n and front - self.t_next <= MAX_LAG:
                break
            self._finalise(self.t_next, self.pending.pop(self.t_next, {}))
            self.t_next += 1
        for k in [k for k in self.pending if k > self.t_next + FS]:  # bound memory vs a runaway clock
            del self.pending[k]

    def _finalise(self, t, slot):
        vals, mask = [], 0
        present = [v for v, q in slot.values() if v is not None]
        for s in range(self.n):
            v = slot.get(s, (None, 1))[0]
            if v is None:
                mask |= 1 << s
                self.stats["filled"] += 1
                v = self.prev_row[s] if self.prev_row else (float(np.median(present)) if present else 0.0)
            vals.append(float(v))
        self.prev_row = vals
        self.store.add_reading(t, vals, mask)
        self.rows_done += 1
        if self.rows_done % FS == 0:
            self.store.prune(t - KEEP_DAYS * FS)
        if not self.commissioned:
            self._commission_step(t, vals, mask)
            return
        self.series.append(vals)
        self.fills.append([(mask >> s) & 1 for s in range(self.n)])
        if (t + 1) % self.stride == 0 and len(self.series) == WIN:
            self._classify(t)

    # ---------------- commissioning ----------------
    def _commission_step(self, t, vals, mask):
        if self.store.get("commission_start") is None:
            self.store.set("commission_start", t)
        if mask == 0:
            self.comm_rows.append(vals)
        n = len(self.comm_rows)
        if n >= self.C:
            Xc = np.array(self.comm_rows).T
            self.coefs = RoomModel.fit(Xc, self.models.mode)            # the room model (neighbour relations)
            if self.noise_floor:
                self.coefs.apply_floor(self.noise_floor)
            res_std = [float(x) for x in self.coefs.sd]
            flat = [s for s in range(self.n) if np.std(Xc[s]) == 0]
            warn = [s for s in range(self.n) if res_std[s] > COMMISSION_MAX_RES_STD] + flat
            self.store.set("room", self.coefs.to_json())
            self.store.set("commission_quality", {"res_std": res_std, "flat": flat})
            with open(os.path.join(LIVE, "edge_room_model.json"), "w") as f:
                json.dump(self.coefs.to_json(), f)
            self.comm_rows = []
            self.emit(T_STATUS, {"t": t, "status": "online", "model": self.models.version,
                                 "msg": f"commissioned on {n} samples of complete data ({self.models.mode} room model)",
                                 "res_std": [round(x, 3) for x in res_std],
                                 "warn_sensors": warn})
            print(f"[edge] commissioning done at t={t}, residual std {np.round(res_std, 3)}"
                  + (f"  WARNING sensors {warn}" if warn else ""))
        elif n and n % max(1, min(FS, self.C // 10)) == 0 and mask == 0:
            self.emit(T_STATUS, {"t": t, "status": "commissioning", "progress": round(n / self.C, 3),
                                 "model": self.models.version})

    # ---------------- classification ----------------
    def _classify(self, t):
        t1 = time.perf_counter()
        Xw = np.array(self.series).T
        nfill = np.array(self.fills).sum(0)
        bad = nfill > FILL_LIMIT
        ok = np.array([not bad[s] and bad[np.arange(self.n) != s].sum() <= 1 for s in range(self.n)])
        F = self.coefs.features(Xw)
        pred, pa, conf = self.models.predict(F)
        pred[~ok] = NO_DATA
        self.stats["no_data_windows"] += int((~ok).sum())
        ms = (time.perf_counter() - t1) * 1000
        self.infer_ms.append(ms)
        self.steps += 1
        rows = []
        occ = self.occupied_frac(t)
        for s in range(self.n):
            p = int(pred[s])
            rows.append((s, t + 1, p, round(float(pa[s]), 4), self.sc[s], round(ms, 3), self.models.version))
            if self.csv:
                self.csv.writerow([s, t + 1, p, round(float(pa[s]), 4), self.sc[s], round(ms, 3)])
            self.decisions.append([s, t + 1, p])
            h = self.raw_hist[s]
            h.append(p)
            del h[:-self.confirm]
            if len(h) < self.confirm or any(x != p for x in h):
                continue                                # not confirmed yet: keep the current state
            if p != self.state[s]:                      # event-based alert: only on change
                self.emit(T_ALERT, {"sid": s, "t": t + 1, "label": label_name(p), "prev": label_name(self.state[s]),
                                    "p_attack": round(float(pa[s]), 3), "conf": round(float(conf[s]), 3),
                                    "device_sc": self.sc[s], "filled": int(nfill[s]), "occupied": occ,
                                    "infer_ms": round(ms, 3), "model": self.models.version})
                self.stats["alerts"] += 1
                if p > 0:
                    print(f"[edge] t={t + 1} sensor {s}: {label_name(p).upper()} (p={pa[s]:.2f})")
                self.state[s] = p
        self.store.add_decisions(rows)
        if self.steps % SUMMARY_EVERY == 0:
            self.send_summary(t + 1)

    def send_summary(self, t):
        last = self.prev_row or [None] * self.n
        self.emit(T_SUMMARY, {
            "t": t, "model": self.models.version,
            "sensors": [{"sid": s, "v": None if last[s] is None else round(last[s], 2), "label": label_name(self.state[s]),
                         "device_sc": self.sc[s]} for s in range(self.n)],
            "decisions": self.decisions,
            "occupied_last_hour": self.occupied_frac(t - 1),
            "infer_ms_p50": round(float(np.median(self.infer_ms)), 3) if self.infer_ms else None,
            "lag_ms_p50": round(float(np.median(self.lag_ms)), 1) if self.lag_ms else None,
            "lag_ms_p95": round(float(np.percentile(self.lag_ms, 95)), 1) if self.lag_ms else None,
            **self.stats})
        self.decisions = []
        if self.csv:
            self.csv_f.flush()


# ====================================================================== MQTT wiring
class Gateway:
    def __init__(self, commission_min, lite=False, db=None, fresh=False, allow_unsigned=False, profile="sim"):
        db = db or os.path.join(LIVE, "edge.db")
        if fresh:
            for p in (db, db + "-wal", db + "-shm", os.path.join(LIVE, "edge_decisions.csv")):
                if os.path.exists(p):
                    os.remove(p)
        self.store = Store(db)
        self.q = queue.Queue()
        self.inflight = {}                 # mid -> outbox id
        self.models = ModelManager(self.store, lite, key=ota_key(), allow_unsigned=allow_unsigned, profile=profile)
        self.core = EdgeCore(self.store, self.models, commission_min, self.emit,
                             csv_path=os.path.join(LIVE, "edge_decisions.csv"))

        self.local = mqtt_client("edge-gw1", connect=False)
        self.split = bool(os.environ.get("CLOUD_MQTT_HOST"))
        will = (T_STATUS, json.dumps({"status": "offline"}), 1, True)
        self.up = mqtt_client("edge-gw1-up", prefix="CLOUD_MQTT", connect=False, will=will,
                              username="edge-gw1") if self.split else self.local
        if not self.split:
            self.local.will_set(*will)
        self.up_ok = False

        def on_local_connect(c, u, f, rc, p=None):
            c.subscribe([(T_READING_SUB, 1), (T_DEV_STATUS_SUB, 1), (T_OCC, 1)] + ([] if self.split else [(T_MODEL_OTA, 1)]))
            if not self.split:
                self.q.put(("_up", True))

        def on_up_connect(c, u, f, rc, p=None):
            c.subscribe(T_MODEL_OTA, qos=1)
            self.q.put(("_up", True))

        self.local.on_connect = on_local_connect
        self.local.on_message = lambda c, u, m: self.q.put((m.topic, m.payload))
        if self.split:
            self.up.on_connect = on_up_connect
            self.up.on_message = lambda c, u, m: self.q.put((m.topic, m.payload))
        self.up.on_disconnect = lambda c, u, f, rc, p=None: self.q.put(("_up", False))
        self.up.on_publish = lambda c, u, mid, rc=None, p=None: self.q.put(("_ack", mid))
        for c in {self.local, self.up}:
            c.connect_async(*c._iot_target, keepalive=30)
            c.loop_start()

    def emit(self, topic, obj):
        """Every upstream message goes through the durable outbox."""
        self.store.outbox_put(topic, json.dumps(obj, separators=(",", ":")))

    def flush(self):
        if not self.up_ok:
            return
        room = 50 - len(self.inflight)
        if room <= 0:
            return
        for oid, topic, payload in self.store.outbox_pending(room, exclude=set(self.inflight.values())):
            info = self.up.publish(topic, payload, qos=1, retain=(topic == T_STATUS))
            if info.rc != 0:
                break
            self.inflight[info.mid] = oid
            self.core.stats["msgs_out"] += 1
            self.core.stats["bytes_out"] += len(payload) + len(topic)

    def run(self):
        if self.core.commissioned:
            self.emit(T_STATUS, {"status": "online", "model": self.models.version,
                                 "msg": "restarted; commissioning restored from local storage"})
            print(f"[edge] restored commissioning from {self.store.db}; model {self.models.version}")
        else:
            self.emit(T_STATUS, {"status": "commissioning", "progress": round(len(self.core.comm_rows) / self.core.C, 3),
                                 "model": self.models.version})
            print(f"[edge] gw1 up, model {self.models.version}, commissioning for {self.core.C} min"
                  + (" (cloud uplink on a separate broker)" if self.split else ""))
        last_clock = 0
        while True:
            if time.time() - last_clock > 30:     # clock for nodes on a network without NTP
                last_clock = time.time()
                self.local.publish(T_TIME, json.dumps({"epoch": int(last_clock)}), qos=0, retain=True)
            try:
                topic, payload = self.q.get(timeout=0.5)
            except queue.Empty:
                self.flush()
                continue
            if topic == "_ack":
                oid = self.inflight.pop(payload, None)
                if oid is not None:
                    self.store.outbox_mark_sent(oid)
            elif topic == "_up":
                self.up_ok = payload
                if not payload:
                    self.inflight.clear()      # unacknowledged messages stay in the outbox and are resent
            elif topic == T_MODEL_OTA:
                ok, msg = self.models.handle(payload)
                print(f"[edge] OTA {'accepted' if ok else 'REJECTED'}: {msg}")
                self.emit(T_STATUS, {"status": "online", "model": self.models.version, "ota": "accepted" if ok else "rejected",
                                     "msg": msg})
            elif topic == T_OCC:
                self.core.occupancy(payload)
            elif topic.endswith("/status"):
                try:
                    d = json.loads(payload)
                    self.emit(T_STATUS, {"event": f"node_{d.get('state', '?')}", "sid": d.get("sid"),
                                         "fw": d.get("fw"), "boot": d.get("boot")})
                except ValueError:
                    pass
            else:
                self.core.ingest(payload, topic)
            if self.q.qsize() < 50:
                self.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--commission-days", type=float, default=2)
    ap.add_argument("--lite", action="store_true", help="start with the 30-tree lite model")
    ap.add_argument("--fresh", action="store_true", help="wipe local state (new room / demo run)")
    ap.add_argument("--db", help="SQLite path (default artifacts/live/edge.db)")
    ap.add_argument("--allow-unsigned-ota", action="store_true")
    ap.add_argument("--profile", default="sim", help="model set: sim (4 simulated temperatures) or dht11 / dht11_dec (hardware)")
    ap.add_argument("--commission-samples", type=int, help="override --commission-days (fast hardware test)")
    ap.add_argument("--period-s", type=float, help="node sample period (hardware): enables network lag measurement")
    ap.add_argument("--stride", type=int, default=STRIDE, help="samples between decisions")
    ap.add_argument("--confirm", type=int, default=1, help="consecutive equal predictions needed to change state")
    a = ap.parse_args()
    C = a.commission_samples or int(a.commission_days * FS)
    g = Gateway(C, a.lite, a.db, a.fresh, a.allow_unsigned_ota, a.profile)
    g.core.period_s = a.period_s
    g.core.stride, g.core.confirm = a.stride, a.confirm
    g.run()
