"""Room calibration for the FINAL edge model (35 features, false-alarm-capped gate threshold).

Same clean hardware readings and same synthetic attacks at the 3 s time scale as calibrate_room.py, but:
  * every segment is commissioned on its own first COMM_HW clean samples, exactly as the ESP32 does on site
    (room model, standardisation, own-past forecaster: edge35.Commission);
  * evaluation is leave-one-segment-out (the test segment's readings are never used for training);
  * the gate threshold is the one with the best macro F1 on inner validation episodes among those with
    false alarms <= 2 %, as for the final model in the Intel comparison.
The 14-feature model is evaluated under the same protocol for reference.

    python eval/calibrate_room35.py   # -> artifacts/edge_{gate,clf}_room35.ubj, edge_model_meta_room35.json,
                                      #    results/room_calibration35.json
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, HERE]
from common import ART, CLASSES, WIN                                     # noqa: E402
from research import inject, window_labels, Unified, scores                # noqa: E402
from calibrate_room import load, KINDS, SIZE, NOISE_FLOOR, STRIDE_CAL     # noqa: E402
from edge35 import Commission, LAGS, N_FEAT                                # noqa: E402

COMM_HW = 180                     # 9 minutes of clean readings at 3 s
N_TRAIN, N_VAL, N_TEST = 120, 30, 30
FA_CAP = 0.02
THR_GRID = np.round(np.linspace(0.3, 0.98, 35), 3)


def episode(C, X, rng):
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
    starts = np.arange(LAGS, n - WIN + 1, STRIDE_CAL)      # window [a, a+WIN), buffer [a-LAGS, a+WIN)
    F, Y = [], []
    ys = [window_labels(lab[s], starts) for s in range(4)]
    for i, a in enumerate(starts):
        f = C.features(Xa[:, a - LAGS:a + WIN])
        for s in range(4):
            if ys[s][i] >= 0:
                F.append(f[s]); Y.append(ys[s][i])
    return F, Y


def make(segs, comms, idx, reps, seed):
    rng = np.random.default_rng(seed)
    F, Y = [], []
    for i in idx:
        for _ in range(reps):
            f, y = episode(comms[i], segs[i], rng); F += f; Y += y
    return np.array(F), np.array(Y)


def predict(m, F, thr):
    pa = m.gate.predict_proba(F)[:, 1]
    p = np.zeros(len(F), dtype=int)
    k = pa > thr
    if k.any():
        p[k] = m.clf.predict_proba(F[k]).argmax(1) + 1
    return p


def pick_thr(m, Fv, Yv, cols):
    best = (-1, 0.5)
    for th in THR_GRID:
        sc = scores(Yv, predict(m, Fv[:, cols], th))
        if sc["false_alarm"] <= FA_CAP and sc["macro_f1"] > best[0]:
            best = (sc["macro_f1"], float(th))
    return best[1]


def main():
    _, segs = load()
    comms = [Commission(X[:, :COMM_HW], KINDS, "joint", NOISE_FLOOR) for X in segs]
    variants = {"14 features, threshold 0.5": (slice(0, 14), False),
                "35 features, threshold 0.5": (slice(0, N_FEAT), False),
                "35 features, FA-capped threshold (final)": (slice(0, N_FEAT), True)}
    agg = {v: dict(y=[], p=[]) for v in variants}
    for te in range(len(segs)):                                   # leave one segment out
        tr = [i for i in range(len(segs)) if i != te]
        Ftr, Ytr = make(segs, comms, tr, N_TRAIN, 10 + te)
        Fva, Yva = make(segs, comms, tr, N_VAL, 20 + te)
        Fte, Yte = make(segs, comms, [te], N_TEST, 30 + te)
        for v, (cols, cap) in variants.items():
            m = Unified(balance=True).fit(Ftr[:, cols], Ytr)
            thr = pick_thr(m, Fva, Yva, cols) if cap else 0.5
            agg[v]["y"].append(Yte); agg[v]["p"].append(predict(m, Fte[:, cols], thr))
        print(f"segment {te} done", flush=True)
    res = {}
    for v, r in agg.items():
        sc = scores(np.concatenate(r["y"]), np.concatenate(r["p"]))
        res[v] = sc
        print(f"{v:42s} macro F1 {sc['macro_f1']:.3f}  det recall {sc['det_recall']:.3f}  "
              f"false alarm {sc['false_alarm']:.3f}  per class " + " ".join(f"{c}={x:.2f}" for c, x in zip(CLASSES, sc["per_class"])))
    # deployable model: all segments, threshold from inner validation episodes
    all_i = list(range(len(segs)))
    Ftr, Ytr = make(segs, comms, all_i, N_TRAIN, 1)
    Fva, Yva = make(segs, comms, all_i, N_VAL, 2)
    m = Unified(balance=True).fit(Ftr, Ytr)
    thr = pick_thr(m, Fva, Yva, slice(0, N_FEAT))
    m.gate.get_booster().save_model(os.path.join(ART, "edge_gate_room35.ubj"))
    m.clf.get_booster().save_model(os.path.join(ART, "edge_clf_room35.ubj"))
    meta = dict(version=2, profile="room35", n_features=N_FEAT, classes=CLASSES, win=WIN, lags=LAGS,
                stride=STRIDE_CAL, kinds=KINDS, comm_samples=COMM_HW, noise_floor=NOISE_FLOOR, gate_threshold=thr,
                fa_cap=FA_CAP, n_train_windows=int(len(Ytr)), leave_one_segment_out=res,
                segments=[int(s.shape[1]) for s in segs])
    json.dump(meta, open(os.path.join(ART, "edge_model_meta_room35.json"), "w"), indent=1)
    json.dump(meta, open(os.path.join(HERE, "results", "room_calibration35.json"), "w"), indent=1)
    # a sample of real feature buffers for the end-to-end C check
    np.savez(os.path.join(ART, "room35_segments.npz"), *segs)
    print("gate threshold", thr, "saved")


if __name__ == "__main__":
    main()
