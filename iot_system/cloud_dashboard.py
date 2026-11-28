"""CLOUD TIER: fleet dashboard, live scoring, attack console (lab) and signed OTA model push.

The cloud never sees raw readings. It only gets what the edge sends upstream
(alerts on state change + a summary every 2 hours + status events), which is what keeps
the uplink small. Ground truth arrives on a lab-only topic and is used purely to
score the edge live (accuracy, macro F1, detection delay).

Every upstream message is stored in SQLite (artifacts/live/cloud.db) and replayed on start,
so history survives a restart. Set DASH_USER / DASH_PASS to require a login (HTTP Basic;
run behind the HTTPS reverse proxy in deploy/cloud). LAB_MODE=0 disables the attack console
and ground-truth scoring for a production install.

    python cloud_dashboard.py [--fresh]
    env: DASH_HOST (default 127.0.0.1), DASH_PORT (5000), MQTT_* (cloud broker), OTA_KEY / secrets/ota.key
"""
import argparse, base64, hmac, json, os, sqlite3, threading, time
from collections import deque, defaultdict
from functools import wraps
import numpy as np
from flask import Flask, jsonify, request, Response
from sklearn.metrics import f1_score

from common import (N_SENS, WIN, ART, LIVE, T_ALERT, T_SUMMARY, T_STATUS, T_MODEL_OTA, FEATURE_NAMES,
                    T_ATTACK_CMD, T_GT, window_truth, mqtt_client, ota_sign, ensure_ota_key, sha256, CLASSES)

app = Flask(__name__)
lock = threading.Lock()
LAB = os.environ.get("LAB_MODE", "1") != "0"
DB_PATH = os.environ.get("CLOUD_DB", os.path.join(LIVE, "cloud.db"))
S = None
db = None
ctl = None


def new_state():
    return dict(status={}, sensors=[], alerts=deque(maxlen=60), events=deque(maxlen=40), link={}, infer_ms=None,
                model="?", decisions={}, gt=defaultdict(dict), hist=defaultdict(lambda: deque(maxlen=120)), t=0,
                seen_alerts=set(), ota=None, last_msg=None)


# ---------------------------------------------------------------- ingest
def apply_msg(topic, d, wall):
    """Update in-memory state from one upstream message (used live and when replaying the DB)."""
    S["last_msg"] = wall
    if topic == T_ALERT:
        key = (d.get("sid"), d.get("t"), d.get("label"))
        if key in S["seen_alerts"]:
            return                                   # resent from the edge outbox after an outage
        S["seen_alerts"].add(key)
        d["wall"] = time.strftime("%H:%M:%S", time.localtime(wall))
        S["alerts"].appendleft(d)
    elif topic == T_SUMMARY:
        S["sensors"], S["t"], S["model"] = d["sensors"], d["t"], d["model"]
        S["infer_ms"] = d.get("infer_ms_p50")
        S["lag"] = {k: d.get(k) for k in ("lag_ms_p50", "lag_ms_p95", "occupied_last_hour")}
        S["link"] = {k: d[k] for k in ("msgs_in", "bytes_in", "msgs_out", "bytes_out", "filled", "alerts", "dup",
                                       "late", "bad", "sensor_err", "lost_seq", "reboots", "gaps", "no_data_windows")
                     if k in d}
        for s, t, p in d["decisions"]:
            S["decisions"][(s, t)] = p
        for x in d["sensors"]:
            if x.get("v") is not None:
                S["hist"][x["sid"]].append(x["v"])
    elif topic == T_STATUS:
        if "event" in d:
            d["wall"] = time.strftime("%H:%M:%S", time.localtime(wall))
            S["events"].appendleft(d)
        else:
            S["status"] = d
            S["model"] = d.get("model", S["model"])
            if "ota" in d:
                S["ota"] = d
    elif topic == T_GT:
        if "sid" in d:                               # per-node format (simulated or real lab node)
            for i, l in enumerate(d["labels"]):
                S["gt"][int(d["sid"])][d["t0"] + i] = l
        else:                                        # v1 format: all sensors at once
            for s, labs in enumerate(d["labels"]):
                for i, l in enumerate(labs):
                    S["gt"][s][d["t0"] + i] = l


def on_msg(cli, ud, m):
    try:
        d = json.loads(m.payload)
    except ValueError:
        return
    now = time.time()
    with lock:
        db.execute("INSERT INTO msgs(topic, payload, wall) VALUES(?,?,?)", (m.topic, m.payload.decode(), now))
        apply_msg(m.topic, d, now)


def open_db(fresh=False):
    global db, S
    if fresh:
        for p in (DB_PATH, DB_PATH + "-wal", DB_PATH + "-shm"):
            if os.path.exists(p):
                os.remove(p)
    db = sqlite3.connect(DB_PATH, check_same_thread=False, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE IF NOT EXISTS msgs(id INTEGER PRIMARY KEY AUTOINCREMENT, topic TEXT, payload TEXT, wall REAL)")
    S = new_state()
    n = 0
    for topic, payload, wall in db.execute("SELECT topic, payload, wall FROM msgs ORDER BY id"):
        apply_msg(topic, json.loads(payload), wall); n += 1
    return n


# ---------------------------------------------------------------- scoring
def score():
    """Score edge decisions against ground truth (boundary windows kept = realistic stream)."""
    y, p, yp, pp, clean = [], [], [], [], []
    by_sid = defaultdict(list)
    no_data = 0
    for (s, t), pred in sorted(S["decisions"].items()):
        g = S["gt"].get(s, {})
        if t - 1 not in g or t - WIN not in g:
            continue
        if pred < 0:
            no_data += 1
            continue
        lab = np.array([g.get(k, 0) for k in range(t - WIN, t)])
        y.append(window_truth(lab, "all")); p.append(pred); clean.append(bool((lab == 0).all()))
        tp = window_truth(lab, "pilot")
        if tp >= 0:
            yp.append(tp); pp.append(pred)
        by_sid[s].append((t, pred))
    if not y:
        return None
    y, p, clean = np.array(y), np.array(p), np.array(clean)
    cm = np.zeros((5, 5), dtype=int)
    for a, b in zip(y, p):
        cm[a, b] += 1
    # detection delay per attack event
    delays, missed, typed = [], 0, 0
    for s, g in S["gt"].items():
        ts = sorted(g)
        if not ts:
            continue
        lab = np.array([g[k] for k in ts])
        starts = [i for i in range(len(lab)) if lab[i] > 0 and (i == 0 or lab[i - 1] != lab[i])]
        dec = by_sid.get(s, [])
        if not dec:
            continue
        first_dec = dec[0][0]
        for i in starts:
            t_s, k = ts[i], lab[i]
            j = i
            while j < len(lab) and lab[j] == k:
                j += 1
            t_e = ts[j - 1]
            if t_s < first_dec or t_e + WIN > dec[-1][0]:
                continue
            hit = [(t, pr) for t, pr in dec if t_s < t <= t_e + WIN and pr > 0]
            if hit:
                delays.append(hit[0][0] - t_s); typed += any(pr == k for _, pr in hit)
            else:
                missed += 1
    n_ev = len(delays) + missed
    return dict(n_windows=int(len(y)), no_data_windows=no_data, acc=float((y == p).mean()),
                macro_f1=float(f1_score(y, p, average="macro", labels=range(5), zero_division=0)),
                macro_f1_pilot_rule=float(f1_score(yp, pp, average="macro", labels=range(5), zero_division=0)) if yp else None,
                per_class=[float(v) for v in f1_score(y, p, average=None, labels=range(5), zero_division=0)],
                false_alarm=float(((p > 0) & (y == 0)).sum() / max((y == 0).sum(), 1)),
                false_alarm_clean=float((p[clean] > 0).mean()) if clean.any() else None,
                det_recall=float(((p > 0) & (y > 0)).sum() / max((y > 0).sum(), 1)),
                events=n_ev, events_detected=len(delays), events_typed_right=typed,
                delay_median_min=float(np.median(delays)) if delays else None,
                delay_p90_min=float(np.percentile(delays, 90)) if delays else None,
                cm=cm.tolist())


# ---------------------------------------------------------------- auth
def auth_required(f):
    user, pw = os.environ.get("DASH_USER", "admin"), os.environ.get("DASH_PASS")

    @wraps(f)
    def wrapper(*a, **kw):
        if pw:
            au = request.authorization
            if not au or not (hmac.compare_digest(au.username or "", user) and hmac.compare_digest(au.password or "", pw)):
                return Response("login required", 401, {"WWW-Authenticate": 'Basic realm="iot-dashboard"'})
        return f(*a, **kw)
    return wrapper


# ---------------------------------------------------------------- OTA packaging
def build_ota_package(variant="full", gate_path=None, clf_path=None, version=None):
    """Signed package: both models + sha256 + reference predictions the edge must reproduce."""
    import xgboost as xgb
    sfx = "_lite" if variant == "lite" else ""
    gate_path = gate_path or os.path.join(ART, f"edge_gate{sfx}.ubj")
    clf_path = clf_path or os.path.join(ART, f"edge_clf{sfx}.ubj")
    gb, cb = open(gate_path, "rb").read(), open(clf_path, "rb").read()
    g, c = xgb.Booster(), xgb.Booster()
    g.load_model(bytearray(gb)); c.load_model(bytearray(cb))
    X = np.random.default_rng(7).normal(0, 0.5, (8, len(FEATURE_NAMES)))
    pkg = {"version": version or f"v{int(time.time()) % 100000}{sfx}", "created": time.time(),
           "gate": base64.b64encode(gb).decode(), "clf": base64.b64encode(cb).decode(),
           "sha256": {"gate": sha256(gb), "clf": sha256(cb)}, "nonce": base64.b16encode(os.urandom(8)).decode(),
           "selftest": {"X": X.tolist(), "gate": g.inplace_predict(X).tolist(), "clf": c.inplace_predict(X).tolist()}}
    return ota_sign(pkg, ensure_ota_key()), (len(gb) + len(cb)) / 1024


def rollback_package():
    return ota_sign({"action": "rollback", "nonce": base64.b16encode(os.urandom(8)).decode()}, ensure_ota_key())


# ---------------------------------------------------------------- HTTP
@app.get("/api/state")
@auth_required
def api_state():
    with lock:
        sc = score() if LAB else None
        out = dict(status=S["status"], sensors=S["sensors"], alerts=list(S["alerts"])[:25], link=S["link"],
                   infer_ms=S["infer_ms"], model=S["model"], t=S["t"], score=sc, lab=LAB,
                   events=list(S["events"])[:15], ota=S["ota"],
                   edge_last_seen_s=None if S["last_msg"] is None else round(time.time() - S["last_msg"], 1),
                   hist={k: list(v) for k, v in S["hist"].items()})
    return jsonify(out)


@app.post("/api/attack")
@auth_required
def api_attack():
    if not LAB:
        return jsonify(ok=False, error="lab mode off"), 403
    d = request.get_json(force=True)
    try:
        cmd = {"sensor": int(d["sensor"]), "type": str(d["type"]), "minutes": int(d.get("minutes", 180)),
               "magnitude": float(d.get("magnitude", 1.5))}
    except (KeyError, ValueError, TypeError):
        return jsonify(ok=False, error="bad command"), 400
    if not (0 <= cmd["sensor"] < N_SENS and cmd["type"] in CLASSES):
        return jsonify(ok=False, error="bad sensor/type"), 400
    ctl.publish(T_ATTACK_CMD, json.dumps(cmd), qos=1)
    return jsonify(ok=True)


@app.post("/api/ota")
@auth_required
def api_ota():
    d = request.get_json(force=True) or {}
    if d.get("action") == "rollback":
        ctl.publish(T_MODEL_OTA, json.dumps(rollback_package()), qos=1)
        return jsonify(ok=True, version="rollback", kb=0)
    pkg, kb = build_ota_package("lite" if d.get("variant") == "lite" else "full")
    ctl.publish(T_MODEL_OTA, json.dumps(pkg), qos=1)
    return jsonify(ok=True, version=pkg["version"], kb=round(kb))


@app.get("/api/history")
@auth_required
def api_history():
    """Raw upstream log (for offline analysis / retraining)."""
    limit = min(int(request.args.get("limit", 1000)), 20000)
    with lock:
        rows = db.execute("SELECT topic, payload, wall FROM msgs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return jsonify([{"topic": t, "msg": json.loads(p), "wall": w} for t, p, w in rows])


@app.get("/healthz")
def healthz():
    return jsonify(ok=True, mqtt=bool(ctl and ctl.is_connected()))


def report_loop():
    while True:
        time.sleep(10)
        with lock:
            sc = score() if LAB else None
            rep = dict(t=S["t"], model=S["model"], link=S["link"], infer_ms_p50=S["infer_ms"], lag=S.get("lag"),
                       sensors=S["sensors"], status=S["status"], events=list(S["events"])[:20], score=sc)
        if sc:
            with open(os.path.join(LIVE, "live_report.json"), "w") as f:
                json.dump(rep, f, indent=1)


@app.get("/")
@auth_required
def index():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html"), encoding="utf-8") as f:
        return Response(f.read(), mimetype="text/html")


def main():
    global ctl
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="wipe stored history (demo run)")
    a = ap.parse_args()
    n = open_db(a.fresh)
    if n:
        print(f"[cloud] restored {n} stored messages from {DB_PATH}")
    ensure_ota_key()
    ctl = mqtt_client("cloud-1", connect=False)

    def on_connect(c, u, f, rc, p=None):
        c.subscribe([(T_ALERT, 1), (T_SUMMARY, 1), (T_STATUS, 1)] + ([(T_GT, 1)] if LAB else []))

    ctl.on_connect = on_connect
    ctl.on_message = on_msg
    ctl.connect_async(*ctl._iot_target, keepalive=30)
    ctl.loop_start()
    threading.Thread(target=report_loop, daemon=True).start()
    host = os.environ.get("DASH_HOST", "127.0.0.1")
    port = int(os.environ.get("DASH_PORT", "5000"))
    if host not in ("127.0.0.1", "localhost") and not os.environ.get("DASH_PASS"):
        print("[cloud] WARNING: dashboard exposed without DASH_PASS; set a password")
    print(f"[cloud] dashboard on http://{host}:{port}  (lab mode {'on' if LAB else 'off'})")
    app.run(host=host, port=port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
