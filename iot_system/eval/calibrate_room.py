"""Room calibration: retrain the edge classifier on THIS room's own recorded readings at the deployment time scale.

Why: the shipped model was trained on Intel data at 1 reading/min (60-sample window = 1 h). The hardware fast test
samples every 3 s (window = 3 min), where DHT11 readings barely move, so the learned patterns do not transfer.
Calibration = the standard "commission on site" step: take the clean readings the gateway recorded, inject many
synthetic attacks at the real time scale, and train the gate + classifier on them. The room model (neighbour
regression) is the one the gateway learned at commissioning, so features match the live system exactly.

    python eval/calibrate_room.py            # -> artifacts/edge_*_room.ubj + edge_model_meta_room.json
"""
import json, os, sqlite3, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from common import ART, LIVE, RoomModel, CLASSES, FEATURE_NAMES, ISO_NAMES, WIN   # noqa: E402
from research import inject, window_labels, Unified, scores                         # noqa: E402

KINDS = ["temp", "temp", "hum", "hum"]
SIZE = {"temp": 2.0, "hum": 5.0}            # spoof 1.2-4 C / 3-10 %RH, drift 2-6 C / 5-15 %RH (DHT11 scale)
STRIDE_CAL = 10                              # decision every 10 samples (30 s at 3 s sampling)
N_TRAIN, N_TEST = 120, 30                    # injection repetitions per clean segment
STREAM = []                                  # stream index of every window produced (for per-stream reporting)


NOISE_FLOOR = [0.1, 0.1, 1.0, 1.0]           # DHT11 resolution: temperature 0.1 C, humidity 1 %RH
RUNS = [os.path.join(LIVE, "run1"), os.path.join(LIVE, "run2")]   # archived hardware runs used as clean data


def load():
    segs, rm = [], None
    for d in RUNS:
        if os.path.exists(os.path.join(d, "edge.db")):
            r, sg = load_run(d)
            rm = rm or r
            segs += sg
    return rm.apply_floor(NOISE_FLOOR), segs


def load_run(d):
    edge = sqlite3.connect(os.path.join(d, "edge.db"))
    cloud = sqlite3.connect(os.path.join(d, "cloud.db"))
    rm = RoomModel.from_json(json.loads(edge.execute("SELECT v FROM kv WHERE k='room'").fetchone()[0]))
    rows = edge.execute("SELECT t, vals FROM readings WHERE filled=0 ORDER BY t").fetchall()
    gt = {}
    for (p,) in cloud.execute("SELECT payload FROM msgs WHERE topic='lab/groundtruth'"):
        d = json.loads(p)
        for i, l in enumerate(d["labels"]):
            gt[(d["sid"], d["t0"] + i)] = l
    T = np.array([t for t, _ in rows])
    X = np.array([json.loads(v) for _, v in rows]).T
    # attacked samples of each stream are replaced by interpolation between that stream's clean samples
    for s in range(4):
        bad = np.array([gt.get((s, t), 0) > 0 for t in T])
        if bad.any() and (~bad).sum() > 2:
            X[s, bad] = np.interp(T[bad], T[~bad], X[s, ~bad])
    # split at recording gaps (Wi-Fi drop, restarts)
    cuts = np.where(np.diff(T) > 5)[0] + 1
    segs = [X[:, a:b] for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(T)]) if b - a >= 3 * WIN]
    return rm, segs


def episode(rm, X, rng):
    """Single-stream attacks at hardware time scale; features from the live room model, every STRIDE_CAL samples."""
    Xa, lab = X.copy(), np.zeros_like(X, dtype=int)
    t, n = 20, X.shape[1]
    while t < n - 70:
        t += int(rng.integers(20, 80))
        s = int(rng.integers(4))
        L = int(rng.integers(50, 100))
        k = int(rng.integers(1, 5))
        xa, la = inject(X[s], np.random.default_rng(int(rng.integers(1 << 30))), SIZE[KINDS[s]], frac=1.0,
                        start=t, kind_types=(k,), gap=(0, 1), length=(L, L + 1), min_delay=30, tail=L)
        nz = np.nonzero(la)[0]
        if not len(nz):
            break
        a, e = nz[0], min(nz[0] + L, n)
        Xa[s, a:e], lab[s, a:e] = xa[a:e], la[a:e]
        t = e
    E = np.array([rm.expected(Xa, s) for s in range(4)])
    starts = np.arange(0, n - WIN + 1, STRIDE_CAL)
    F, Y = [], []
    for s in range(4):
        y = window_labels(lab[s], starts)
        for a, yy in zip(starts, y):
            if yy >= 0:
                F.append(rm.features(Xa[:, a:a + WIN], E[:, a:a + WIN])[s]); Y.append(yy); STREAM.append(s)
    return F, Y


def main():
    rm, segs = load()
    print(f"room model: {rm.mode}, residual sd {np.round(rm.sd, 3)}; clean segments: {[s.shape[1] for s in segs]} samples")
    rng = np.random.default_rng(0)
    Ftr, Ytr, Fte, Yte, Ste = [], [], [], [], []
    for X in segs:
        for _ in range(N_TRAIN):
            f, y = episode(rm, X, rng); Ftr += f; Ytr += y
        for _ in range(N_TEST):
            STREAM.clear(); f, y = episode(rm, X, rng); Fte += f; Yte += y; Ste += STREAM
    Ftr, Ytr, Fte, Yte = map(np.array, (Ftr, Ytr, Fte, Yte))
    print("train windows", len(Ytr), np.bincount(Ytr, minlength=5), " test windows", len(Yte))
    m = Unified(balance=True).fit(Ftr, Ytr)
    sc = scores(Yte, m.predict(Fte))
    print(f"held-out injections: macro F1 {sc['macro_f1']:.3f}, per class " +
          " ".join(f"{c}={v:.2f}" for c, v in zip(CLASSES, sc["per_class"])) +
          f", detection recall {sc['det_recall']:.2f}, false alarm {sc['false_alarm']:.3f}")
    P, St = m.predict(Fte), np.array(Ste)
    names = ["temp A", "temp B", "hum A", "hum B"]
    per_stream = {}
    print("recall of the right TYPE per stream (attack windows):")
    for s_ in range(4):
        row = {}
        for k in range(1, 5):
            msk = (St == s_) & (Yte == k)
            row[CLASSES[k]] = float((P[msk] == k).mean()) if msk.any() else None
        det = float((P[(St == s_) & (Yte > 0)] > 0).mean())
        per_stream[names[s_]] = dict(row, detected=det)
        print(f"  {names[s_]:7s} detected {det:.2f}  " + "  ".join(f"{c}={v:.2f}" for c, v in row.items()))
    m.gate.get_booster().save_model(os.path.join(ART, "edge_gate_room.ubj"))
    m.clf.get_booster().save_model(os.path.join(ART, "edge_clf_room.ubj"))
    meta = dict(version=1, profile="room", mode=rm.mode, n_features=int(Ftr.shape[1]), features=FEATURE_NAMES + ISO_NAMES,
                classes=CLASSES, win=WIN, stride=STRIDE_CAL, kinds=KINDS, attack_size=SIZE,
                trained_on="this room's own clean readings (hardware runs 1+2) + synthetic attacks (3 s sampling)",
                noise_floor=NOISE_FLOOR,
                n_train_windows=int(len(Ytr)), held_out_scores=sc, per_stream_type_recall=per_stream)
    json.dump(meta, open(os.path.join(ART, "edge_model_meta_room.json"), "w"), indent=1)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(meta, open(os.path.join(HERE, "results", "room_calibration.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
