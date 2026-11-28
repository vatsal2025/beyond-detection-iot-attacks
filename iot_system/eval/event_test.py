"""Event-level test of the hardware attack plan on real Intel Berkeley Lab rooms (2 motes -> T_A, T_B, RH_A, RH_B).

Each trial replays the exact lab plan used on the hardware (lab_schedule.py OBSERVABLE: spoof T_A +3 C, drift RH_B
+10 %RH, stuck T_A, replay RH_B from 400 samples earlier, spoof T_B -3 C; 60/90-sample attacks, 50-sample gaps) on a
room the model never saw (leave-rooms-out). Data is 1 reading/min, so a 60-sample window = 1 hour (real deployment pace).
An attack counts as DETECTED if any decision on that stream flags an attack during [start, end + window], and NAMED
if the majority label of those alarm decisions is the true type. A trial passes if all 5 are detected / named.

    python eval/event_test.py [--profile dht11_dec] [--stride 10]
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))
from common import FS, WIN, CLASSES, RoomModel                        # noqa: E402
from research import build_episode, quantize, Unified               # noqa: E402
import intel                                                        # noqa: E402

PLAN = [(0, 3, 60, 3.0), (3, 4, 90, 10.0), (0, 1, 60, 0.0), (3, 2, 60, 0.0), (1, 3, 60, -3.0)]  # (stream, type, len, mag)
GAP, LEAD, DELAY = 50, 70, 400
SETTLE = int(os.environ.get("SETTLE", "0"))    # samples an alarm must last before its type is final
COMM = 2 * FS
FLOOR = {"dht11_dec": [0.1, 0.1, 1.0, 1.0], "dht11": [1.0, 1.0, 1.0, 1.0], "raw": [0.01, 0.01, 0.1, 0.1]}


def apply_plan(X, t0):
    """Inject the lab plan starting at sample t0. Returns attacked copy, per-stream labels, event list."""
    Xa, lab, events = X.copy(), np.zeros_like(X, dtype=int), []
    t = t0 + LEAD
    for s, k, L, mag in PLAN:
        a, b = t, t + L
        if k == 1:
            Xa[s, a:b] = Xa[s, a - 1]
        elif k == 2:
            Xa[s, a:b] = X[s, a - DELAY:b - DELAY]
        elif k == 3:
            Xa[s, a:b] = X[s, a:b] + mag
        else:
            Xa[s, a:b] = X[s, a:b] + mag * np.arange(L) / L
        lab[s, a:b] = k
        events.append((s, k, a, b))
        t = b + GAP
    return Xa, lab, events, t


def run_trial(model, rm, Xa, lab, events, t_end, stride, step_quant):
    """Decisions every `stride` samples over the plan period; returns per-event results + clean-window false alarms."""
    E = np.array([rm.expected(Xa, s) for s in range(4)])
    starts = np.arange(events[0][2] - WIN - LEAD + 10, t_end, stride)
    dec = {s: [] for s in range(4)}
    fa, clean = 0, 0
    for a in starts:
        if a < 0 or a + WIN > Xa.shape[1]:
            continue
        F = rm.features(Xa[:, a:a + WIN], E[:, a:a + WIN])
        P = model.predict(F)
        for s in range(4):
            dec[s].append((a + WIN, int(P[s])))
            if not lab[s, a:a + WIN].any():
                clean += 1; fa += int(P[s] > 0)
    res = []
    for s, k, a, b in events:
        hd = [(t, p) for t, p in dec[s] if a < t <= b + WIN and p > 0]
        hits = [p for _, p in hd]
        # deployable "settled" naming: once an alarm has lasted SETTLE samples, name it by the majority of the
        # decisions from then on (the early decisions see a half-covered window and confuse step shapes)
        settled = [p for t, p in hd if t >= hd[0][0] + SETTLE] if hd else []
        pool = settled or hits
        major = max(set(pool), key=pool.count) if pool else None
        res.append(dict(stream=s, attack=CLASSES[k], detected=bool(hits), named=major == k,
                        majority=CLASSES[major] if major else None))
    return res, fa, clean


def run_fold(args):
    f, profile, stride, sizes = args
    rooms = intel.rooms("dht")
    groups = sorted({r["motes"] for r in rooms})
    rng = np.random.default_rng(0)
    rng.shuffle(groups)
    fold = {g: i % 5 for i, g in enumerate(groups)}
    Ftr, Ytr = [], []
    for i, r in enumerate(rooms):
        if fold[r["motes"]] == f:
            continue
        X = quantize(r["X"], r["kinds"], profile)
        for size in sizes:                    # cover the attack magnitudes we test (spoof up to ~4 C)
            for threat in ("independent", "single"):
                F, Y, _ = build_episode(X, r["kinds"], np.random.default_rng(7000 + i + int(100 * size)), mode="joint",
                                        threat=threat, size=size)
                Ftr.append(F); Ytr.append(Y)
    model = Unified(n_jobs=2).fit(np.vstack(Ftr), np.concatenate(Ytr))
    trials, fa_tot, clean_tot = [], 0, 0
    span = LEAD + sum(L + GAP for _, _, L, _ in PLAN)
    for r in rooms:
        if fold[r["motes"]] != f:
            continue
        X = quantize(r["X"], r["kinds"], profile)
        rm = RoomModel.fit(X[:, :COMM], "joint").apply_floor(FLOOR[profile])
        t0 = COMM + DELAY
        while t0 + span + WIN < X.shape[1]:
            Xa, lab, events, t_end = apply_plan(X, t0)
            res, fa, clean = run_trial(model, rm, Xa, lab, events, t_end, stride, None)
            trials.append(dict(room=str(r["motes"]), t0=int(t0), events=res))
            fa_tot += fa; clean_tot += clean
            t0 = t_end + 100
    print(f"fold {f}: {len(trials)} trials", flush=True)
    return trials, fa_tot, clean_tot


def main():
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="dht11_dec")
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--sizes", default="1", help="attack-size multipliers used for training, e.g. 1,2")
    a = ap.parse_args()
    with Pool(a.workers) as pool:
        sizes = [float(x) for x in a.sizes.split(",")]
        parts = pool.map(run_fold, [(f, a.profile, a.stride, sizes) for f in range(5)])
    trials = [t for p in parts for t in p[0]]
    fa_tot, clean_tot = sum(p[1] for p in parts), sum(p[2] for p in parts)

    n = len(trials)
    det5 = sum(all(e["detected"] for e in t["events"]) for t in trials)
    nam5 = sum(all(e["named"] for e in t["events"]) for t in trials)
    both5 = sum(all(e["detected"] and e["named"] for e in t["events"]) for t in trials)
    per = {}
    for j, (s, k, L, mag) in enumerate(PLAN):
        ev = [t["events"][j] for t in trials]
        from collections import Counter
        per[f"{CLASSES[k]} on stream {s}"] = dict(detected=np.mean([e["detected"] for e in ev]),
                                                 named=np.mean([e["named"] for e in ev]),
                                                 named_as=dict(Counter(e["majority"] for e in ev)))
    avg_det = np.mean([sum(e["detected"] for e in t["events"]) for t in trials])
    avg_nam = np.mean([sum(e["named"] for e in t["events"]) for t in trials])
    out = dict(profile=a.profile, stride=a.stride, train_sizes=a.sizes, trials=n, all5_detected=det5 / n, all5_named=nam5 / n,
               all5_both=both5 / n, mean_detected_of_5=avg_det, mean_named_of_5=avg_nam,
               false_alarm_clean_windows=fa_tot / max(clean_tot, 1), per_attack=per)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(HERE, "results", f"event_test_{a.profile}_sizes{a.sizes.replace(',', '-')}.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=lambda x: round(float(x), 3)))


if __name__ == "__main__":
    main()
