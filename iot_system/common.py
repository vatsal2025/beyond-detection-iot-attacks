"""Shared constants, topics, payload schema, MQTT/TLS and feature code for the device / edge / cloud tiers.

Feature maths is identical to pilot_experiment.py so the models trained offline
are the same models that run on the live stream.

Configuration comes from environment variables so the same code runs in the
single-laptop demo and in a split deployment (edge gateway + remote cloud):

  MQTT_HOST / MQTT_PORT          broker this process talks to (edge: the local gateway broker)
  MQTT_TLS_CA                    CA certificate -> use TLS (port is usually 8883)
  MQTT_USER / MQTT_PASS          override credentials (otherwise secrets/mqtt_passwords.json by client id)
  CLOUD_MQTT_HOST / _PORT / _TLS_CA / _USER / _PASS
                                 edge only: separate uplink to the cloud broker (unset = same broker)
  ROOM / GATEWAY_ID              topic names (default room1 / gw1)
  OTA_KEY or secrets/ota.key     shared HMAC key that signs model updates
"""
import os, sys, json, hmac, hashlib, base64
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import pilot_experiment as pe  # noqa: E402

CLASSES = pe.CLASSES          # normal, stuck, replay, spoof, drift
NO_DATA = -1                  # edge state when a window has too many missing readings
N_SENS, WIN, STRIDE, FS = pe.N_SENS, pe.WIN, pe.STRIDE, pe.FS
ART = os.path.join(HERE, "artifacts")
LIVE = os.path.join(ART, "live")
SECRETS = os.path.join(HERE, "secrets")
os.makedirs(LIVE, exist_ok=True)

BROKER_HOST = os.environ.get("MQTT_HOST", "127.0.0.1")
BROKER_PORT = int(os.environ.get("MQTT_PORT", "1883"))
ROOM = os.environ.get("ROOM", "room1")
GW = os.environ.get("GATEWAY_ID", "gw1")
PROTOCOL_VERSION = 2

# MQTT topic map
T_READING = f"plant/{ROOM}/sensor/{{sid}}/reading"        # device -> edge (raw, 1/min)
T_READING_SUB = f"plant/{ROOM}/sensor/+/reading"
T_DEV_STATUS = f"plant/{ROOM}/sensor/{{sid}}/status"      # device -> edge (online / offline LWT, retained)
T_DEV_STATUS_SUB = f"plant/{ROOM}/sensor/+/status"
T_OCC = f"plant/{ROOM}/occupancy"                          # serial bridge -> edge (PIR, per minute)
T_TIME = f"plant/{ROOM}/time"                              # edge -> devices (clock when there is no NTP)
T_ALERT = f"edge/{GW}/alert"                               # edge -> cloud (event based)
T_SUMMARY = f"edge/{GW}/summary"                           # edge -> cloud (periodic, compact)
T_STATUS = f"edge/{GW}/status"                             # edge -> cloud (commissioning, OTA result, ...)
T_MODEL_OTA = f"cloud/models/edge/{GW}"                    # cloud -> edge (signed model update / rollback)
T_ATTACK_CMD = "lab/attacker/cmd"                          # lab only: trigger an attack on a node
T_GT = "lab/groundtruth"                                   # lab only: true labels, for scoring

FEATURE_NAMES = ["res_mean", "res_std", "res_min", "res_max", "res_slope", "raw_std",
                 "longest_run", "frac_flat", "nb_corr", "mean_abs_step"]
# features a node can compute from its OWN readings (no neighbours needed)
DEVICE_FEATS = [5, 6, 7, 9]

_TT = np.arange(WIN) - (WIN - 1) / 2
_TT2 = (_TT ** 2).sum()


def label_name(k):
    return "no_data" if k == NO_DATA else CLASSES[k]


# ---------------------------------------------------------------- features
def device_features(w):
    """Own-sensor features, computable on the microcontroller."""
    dx = np.diff(w)
    return [w.std(), pe.longest_run(w) / WIN, (dx == 0).mean(), np.abs(dx).mean()]


def step_corr(dx, dn):
    """Pearson correlation of two step series; a series whose steps are constant to within 0.1 % (a flat or
    perfectly linear window) has no step pattern and gives 0. Without the tolerance the value of a perfect ramp is
    decided by floating-point rounding (and differs between the laptop and the microcontroller)."""
    ok = lambda d: d.std() > 1e-3 * np.abs(d).mean()
    return float(np.corrcoef(dx, dn)[0, 1]) if ok(dx) and ok(dn) else 0.0


def window_features(w, nw):
    """All 10 features for one window: w = sensor window, nw = neighbour-based expected window."""
    rw = w - nw
    dx, dn = np.diff(w), np.diff(nw)
    corr = step_corr(dx, dn)
    if rw.max() == rw.min():                # constant residual: exact values, not floating-point noise
        rm, rs, sl = float(rw[0]), 0.0, 0.0
    else:
        rm, rs, sl = rw.mean(), rw.std(), (_TT * rw).sum() / _TT2
    return [rm, rs, rw.min(), rw.max(), sl,
            w.std() if w.max() > w.min() else 0.0, pe.longest_run(w) / WIN, (dx == 0).mean(), corr, np.abs(dx).mean()]


def edge_window_features(Xw, coefs):
    """Xw: (N_SENS, WIN) aligned windows from all sensors -> (N_SENS, 10) features."""
    return np.array([window_features(Xw[s], pe.expected(Xw, coefs, s)) for s in range(N_SENS)])


ISO_NAMES = ["res_norm", "iso_score", "iso_margin", "res_z"]
RES_STEP = os.environ.get("RES_STEP", "0") == "1"       # experimental spoof-vs-replay features (2 extra)


class RoomModel:
    """What the gateway learns about the room at commissioning: how each stream follows the others.

    mode "pairwise": median of the 3 one-to-one linear maps (pilot design; right for 4 temperature sensors).
    mode "joint"   : each stream regressed on all 3 others at once (right for 2 temperatures + 2 humidities,
                     where one-to-one temperature<->humidity maps are poor), plus 4 isolation features.
                     An attack on stream j shifts every residual in a known pattern (+1 on j, -coef on the
                     others); iso_score measures how well the window's residuals match "the attack is on me".
    """

    def __init__(self, mode, coefs, sd=None, n=N_SENS):
        self.mode, self.coefs, self.n = mode, coefs, n
        self.sd = np.asarray(sd if sd is not None else np.ones(n), dtype=float)
        if mode == "joint":
            V = np.zeros((n, n))
            for j in range(n):
                for k in range(n):
                    V[j, k] = 1.0 if k == j else -self.coefs[k][self._others(k).index(j)]
            self.V = V / self.sd                       # attack signature of stream j, in noise units

    def _others(self, s):
        return [j for j in range(self.n) if j != s]

    def apply_floor(self, floor):
        """No stream can be quieter than its sensor's resolution (e.g. DHT11: 0.1 C, 1 %RH). Without this, a stream
        that sat perfectly still during commissioning gets sd ~0 and any tiny residual looks like a huge attack."""
        self.sd = np.maximum(self.sd, np.asarray(floor, dtype=float))
        if self.mode == "joint":
            self.__init__(self.mode, self.coefs, self.sd, self.n)
        return self

    @property
    def n_features(self):
        return 10 + (len(ISO_NAMES) if self.mode == "joint" else 0) + (2 if RES_STEP else 0)

    @classmethod
    def fit(cls, Xc, mode="pairwise"):
        n = Xc.shape[0]
        if mode == "pairwise":
            m = cls(mode, pe.fit_expected(Xc), n=n)
        else:
            A1 = np.ones(Xc.shape[1])
            coefs = [np.linalg.lstsq(np.c_[Xc[[j for j in range(n) if j != s]].T, A1], Xc[s], rcond=None)[0]
                     for s in range(n)]
            m = cls(mode, coefs, np.ones(n), n)
        sd = [max(float(np.std(Xc[s] - m.expected(Xc, s))), 1e-3) for s in range(n)]
        return cls(mode, m.coefs, sd, n)

    def expected(self, X, s):
        if self.mode == "pairwise":
            return pe.expected(X, self.coefs, s)
        o = self._others(s)
        return X[o].T @ self.coefs[s][:-1] + self.coefs[s][-1]

    def _iso(self, z):
        """z: mean residual per stream / sd -> per-stream [res_norm, iso_score, iso_margin, res_z]."""
        zz = float(z @ z) + 1e-9
        e = np.array([(z @ v) ** 2 / ((v @ v) * zz) for v in self.V])
        out = []
        for s in range(self.n):
            out.append([np.sqrt(zz), e[s], e[s] - np.delete(e, s).max(), z[s]])
        return out

    def features(self, Xw, E=None):
        """Xw: (n, WIN) aligned window -> (n, n_features)."""
        E = np.array([self.expected(Xw, s) for s in range(self.n)]) if E is None else E
        F = [window_features(Xw[s], E[s]) for s in range(self.n)]
        if self.mode == "joint":
            iso = self._iso((Xw - E).mean(1) / self.sd)
            F = [f + iso[s] for s, f in enumerate(F)]
        if RES_STEP:
            # spoof vs replay: a spoof shifts the level but keeps the sensor's step-to-step changes in line with
            # its neighbours (residual changes ~ noise); a replay's steps come from another time (residual jumps around)
            dR = np.diff(Xw - E, axis=1)
            F = [f + [float(np.abs(dR[s]).mean() / self.sd[s]), float(dR[s].std() / self.sd[s])] for s, f in enumerate(F)]
        return np.array(F)

    def series_features(self, X, first=0):
        """Features of every window (stride STRIDE) of a long series -> (n_windows, n, n_features), starts."""
        E = np.array([self.expected(X, s) for s in range(self.n)])
        starts = np.arange(first, X.shape[1] - WIN + 1, STRIDE)
        return np.array([self.features(X[:, a:a + WIN], E[:, a:a + WIN]) for a in starts]), starts

    def to_json(self):
        c = coefs_to_json(self.coefs) if self.mode == "pairwise" else [list(map(float, v)) for v in self.coefs]
        return {"mode": self.mode, "coefs": c, "sd": list(map(float, self.sd))}

    @classmethod
    def from_json(cls, d):
        if "mode" not in d:                                   # v1 file: plain pairwise coefficient dict
            return cls("pairwise", coefs_from_json(d))
        c = coefs_from_json(d["coefs"]) if d["mode"] == "pairwise" else [np.array(v) for v in d["coefs"]]
        return cls(d["mode"], c, d.get("sd"))


def coefs_to_json(coefs):
    return {f"{s},{j}": list(map(float, v)) for (s, j), v in coefs.items()}


def coefs_from_json(d):
    return {tuple(map(int, k.split(","))): np.array(v) for k, v in d.items()}


def tree_predict(tree, x):
    """Evaluate the exported device tree (same logic as the generated C code)."""
    n = 0
    while tree["left"][n] != -1:
        n = tree["left"][n] if x[tree["feature"][n]] <= tree["threshold"][n] else tree["right"][n]
    return tree["value"][n]


def load_json(name):
    with open(os.path.join(ART, name)) as f:
        return json.load(f)


# ---------------------------------------------------------------- reading payload (protocol v2)
class BadPayload(ValueError):
    pass


def make_reading(sid, t, v, sc=0, seq=None, boot=0, q=0):
    """Device -> edge payload. t = minute timestamp (epoch minute on real nodes, sim minute in the demo).
    q = 0 ok, 1 sensor error (v is null). boot = random id chosen at power-up (detects reboots)."""
    d = {"sid": int(sid), "boot": int(boot), "seq": int(t if seq is None else seq), "t": int(t),
         "v": None if q else round(float(v), 3), "sc": int(sc), "q": int(q)}
    return json.dumps(d, separators=(",", ":"))


def parse_reading(payload, n_sens=N_SENS):
    """Validate a reading. Accepts protocol v1 (no boot / q) too. Raises BadPayload."""
    try:
        d = json.loads(payload)
        sid, t = int(d["sid"]), int(d["t"])
        q = int(d.get("q", 0))
        v = d.get("v")
        v = None if (q or v is None) else float(v)
    except (ValueError, TypeError, KeyError) as e:
        raise BadPayload(str(e)) from None
    if not 0 <= sid < n_sens:
        raise BadPayload(f"unknown sensor id {sid}")
    if v is not None and not (np.isfinite(v) and -55.0 <= v <= 125.0):    # DS18B20 range
        v, q = None, 1
    if v is None and q == 0:
        q = 1
    return dict(sid=sid, t=t, v=v, q=q, sc=int(d.get("sc", 0)), seq=int(d.get("seq", t)),
                boot=int(d.get("boot", 0)))


# ---------------------------------------------------------------- MQTT
def _passwords():
    p = os.path.join(SECRETS, "mqtt_passwords.json")
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return {}


def mqtt_client(client_id, prefix="MQTT", connect=True, will=None, username=None):
    """paho client for this process. prefix='CLOUD_MQTT' selects the edge's cloud uplink settings.
    Credentials: <prefix>_USER/_PASS env, else secrets/mqtt_passwords.json[username or client_id]."""
    import paho.mqtt.client as mqtt
    env = lambda k, dflt=None: os.environ.get(f"{prefix}_{k}", dflt)
    host = env("HOST", BROKER_HOST if prefix == "MQTT" else None) or BROKER_HOST
    port = int(env("PORT", BROKER_PORT if prefix == "MQTT" else None) or BROKER_PORT)
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    user = env("USER") or username or client_id
    pw = env("PASS") or _passwords().get(user)
    if pw:
        c.username_pw_set(user, pw)
    ca = env("TLS_CA")
    if ca:
        c.tls_set(ca_certs=ca)
    if will:
        c.will_set(*will)
    c.reconnect_delay_set(1, 30)
    if connect:
        c.connect(host, port, keepalive=30)
    c._iot_target = (host, port)
    return c


# ---------------------------------------------------------------- OTA signing
def ota_key():
    k = os.environ.get("OTA_KEY")
    if k:
        return k.encode()
    p = os.path.join(SECRETS, "ota.key")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return f.read().strip()
    return None


def ensure_ota_key():
    """Demo convenience: create secrets/ota.key on first run (copy it to the edge in a real install)."""
    if ota_key() is None:
        os.makedirs(SECRETS, exist_ok=True)
        with open(os.path.join(SECRETS, "ota.key"), "w") as f:
            f.write(base64.b64encode(os.urandom(32)).decode())
    return ota_key()


def _ota_msg(pkg):
    if pkg.get("action") == "rollback":
        return f"rollback|{pkg['nonce']}".encode()
    return f"{pkg['version']}|{pkg['sha256']['gate']}|{pkg['sha256']['clf']}|{pkg['nonce']}".encode()


def ota_sign(pkg, key):
    pkg["sig"] = hmac.new(key, _ota_msg(pkg), hashlib.sha256).hexdigest()
    return pkg


def ota_verify(pkg, key):
    if not key or "sig" not in pkg:
        return False
    return hmac.compare_digest(pkg["sig"], hmac.new(key, _ota_msg(pkg), hashlib.sha256).hexdigest())


def sha256(b):
    return hashlib.sha256(b).hexdigest()


# ---------------------------------------------------------------- scoring helper
def window_truth(lab, mode="all"):
    """True label of a window. mode='pilot': pilot rule (boundary windows -> -1).
    mode='all': majority label, used for the live stream where boundary windows are kept."""
    vals, cnt = np.unique(lab, return_counts=True)
    if mode == "pilot":
        top = vals[np.argmax(cnt)]
        if top != 0 and cnt.max() / len(lab) >= 0.5:
            return int(top)
        return 0 if (lab == 0).all() else -1
    att = lab[lab > 0]
    if len(att) >= len(lab) / 2:
        v, c = np.unique(att, return_counts=True)
        return int(v[np.argmax(c)])
    return 0
