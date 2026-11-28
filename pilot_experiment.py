"""Pilot experiment: unified vs separate vs detect-only on simulated IoT temperature sensors.

Simulated data because the public dataset could not be downloaded in this environment.
"""
import json, time, io, pickle, sys
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar

CLASSES = ["normal", "stuck", "replay", "spoof", "drift"]
N_SENS = 4
DAYS = 20
FS = 1440          # samples per day (1 per minute)
WIN = 60           # 1-hour window
STRIDE = 30
N = DAYS * FS


def simulate(rng):
    t = np.arange(N)
    # shared "room/weather" component: daily cycle + slow AR(1)
    daily = 3.0 * np.sin(2 * np.pi * (t / FS - 0.25))
    ar = np.zeros(N)
    e = rng.normal(0, 0.02, N)
    for i in range(1, N):
        ar[i] = 0.999 * ar[i - 1] + e[i]
    shared = 22 + daily + ar
    X = np.zeros((N_SENS, N))
    for s in range(N_SENS):
        local = np.zeros(N)
        el = rng.normal(0, 0.01, N)
        for i in range(1, N):
            local[i] = 0.995 * local[i - 1] + el[i]
        gain = rng.uniform(0.8, 1.2)
        off = rng.uniform(-1.5, 1.5)
        x = shared * gain + off + local + rng.normal(0, 0.08, N)
        X[s] = np.round(x / 0.05) * 0.05  # 0.05 degree ADC resolution
    return X


def inject(x, rng, scale=1.0, frac=0.2):
    """Inject non-overlapping attack segments into one sensor trace. Returns attacked trace + per-sample labels."""
    x = x.copy()
    lab = np.zeros(N, dtype=int)
    budget = int(frac * N)
    used = 0
    t = FS  # leave first day clean (replay needs history)
    while used < budget and t < N - 300:
        t += rng.integers(120, 900)
        L = int(rng.integers(90, 300))
        t1, t2 = t, min(t + L, N)
        k = int(rng.integers(1, 5))
        if k == 1:  # stuck
            x[t1:t2] = x[t1]
        elif k == 2:  # replay
            d = int(rng.integers(120, FS))
            x[t1:t2] = x[t1 - d:t2 - d]
        elif k == 3:  # spoof
            c = rng.uniform(0.6, 2.0) * scale * rng.choice([-1, 1])
            x[t1:t2] = x[t1:t2] + c
        else:  # drift
            total = rng.uniform(1.0, 3.0) * scale * rng.choice([-1, 1])
            x[t1:t2] = x[t1:t2] + total * np.arange(t2 - t1) / (t2 - t1)
        lab[t1:t2] = k
        used += t2 - t1
        t = t2
    return x, lab


def fit_expected(Xclean_train):
    """Pairwise linear maps sensor j -> sensor s, fit on the clean training part."""
    coefs = {}
    for s in range(N_SENS):
        for j in range(N_SENS):
            if j == s: continue
            A = np.vstack([Xclean_train[j], np.ones(Xclean_train.shape[1])]).T
            coefs[(s, j)] = np.linalg.lstsq(A, Xclean_train[s], rcond=None)[0]
    return coefs


def expected(X, coefs, s):
    """Robust expected value: median of the neighbours' individual predictions (one bad neighbour cannot move it)."""
    preds = [coefs[(s, j)][0] * X[j] + coefs[(s, j)][1] for j in range(N_SENS) if j != s]
    return np.median(np.vstack(preds), axis=0)


def longest_run(w):
    d = np.diff(w) == 0
    best = cur = 0
    for v in d:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def features(X, coefs, s):
    x = X[s]
    nb = expected(X, coefs, s)
    r = x - nb
    feats = []
    tt = np.arange(WIN) - (WIN - 1) / 2
    for a in range(0, N - WIN + 1, STRIDE):
        w, rw, nw = x[a:a + WIN], r[a:a + WIN], nb[a:a + WIN]
        dx, dn = np.diff(w), np.diff(nw)
        corr = np.corrcoef(dx, dn)[0, 1] if dx.std() > 0 and dn.std() > 0 else 0.0
        feats.append([
            rw.mean(), rw.std(), rw.min(), rw.max(),
            (tt * rw).sum() / (tt ** 2).sum(),       # residual slope
            w.std(),
            longest_run(w) / WIN,                      # time stuck at one value
            (dx == 0).mean(),
            corr,                                      # match with neighbours
            np.abs(dx).mean(),
        ])
    return np.array(feats)


def window_labels(lab):
    ys = []
    for a in range(0, N - WIN + 1, STRIDE):
        seg = lab[a:a + WIN]
        vals, cnt = np.unique(seg, return_counts=True)
        top = vals[np.argmax(cnt)]
        if top != 0 and cnt.max() / WIN >= 0.5:
            ys.append(top)
        elif (seg == 0).all():
            ys.append(0)
        else:
            ys.append(-1)  # mixed boundary window: dropped from train and test
    return np.array(ys)


def build(seed, scale_test=1.0):
    rng = np.random.default_rng(seed)
    Xc = simulate(rng)
    split = int(0.6 * N)
    coefs = fit_expected(Xc[:, :split])
    Xa = Xc.copy()
    labs = np.zeros_like(Xc, dtype=int)
    for s in range(N_SENS):
        # train part uses normal magnitudes; test part may be scaled (subtle attacks)
        xa1, l1 = inject(Xc[s], rng, scale=1.0)
        xa2, l2 = inject(Xc[s], rng, scale=scale_test)
        Xa[s, :split], labs[s, :split] = xa1[:split], l1[:split]
        Xa[s, split:], labs[s, split:] = xa2[split:], l2[split:]
    F, Y, part = [], [], []
    starts = np.arange(0, N - WIN + 1, STRIDE)
    for s in range(N_SENS):
        F.append(features(Xa, coefs, s))
        Y.append(window_labels(labs[s]))
        part.append(starts + WIN <= split)
    F, Y, part = np.vstack(F), np.concatenate(Y), np.concatenate(part)
    keep = Y >= 0
    F, Y, part = F[keep], Y[keep], part[keep]
    return F[part], Y[part], F[~part], Y[~part]


def xgb(nc=2):
    kw = dict(n_estimators=100, max_depth=4, learning_rate=0.1, subsample=0.9, n_jobs=4, verbosity=0)
    if nc > 2:
        kw.update(objective="multi:softprob", num_class=nc)
    return XGBClassifier(**kw)


def size_kb(models):
    tot = 0
    for m in models:
        tot += len(m.get_booster().save_raw("ubj"))
    return tot / 1024


def run(seed, scale_test=1.0):
    Ftr, Ytr, Fte, Yte = build(seed, scale_test)
    out = {}
    yb_te = (Yte > 0).astype(int)

    # 1) detect-only: threshold on max |residual| window stat, set at 99th pct of clean training windows
    stat_tr = np.maximum(np.abs(Ftr[:, 2]), np.abs(Ftr[:, 3]))
    tau = np.percentile(stat_tr[Ytr == 0], 99)
    stat_te = np.maximum(np.abs(Fte[:, 2]), np.abs(Fte[:, 3]))
    pd_ = (stat_te > tau).astype(int)
    p, r, f, _ = precision_recall_fscore_support(yb_te, pd_, average="binary", zero_division=0)
    out["detect_only"] = dict(det_p=p, det_r=r, det_f1=f, fpr=pd_[yb_te == 0].mean(), acc=None, size_kb=0.004,
                              pred=None)

    # 2) separate detectors: each trained on normal vs its own type only
    dets, probs = [], []
    t0 = time.perf_counter()
    for k in range(1, 5):
        m = (Ytr == 0) | (Ytr == k)
        d = xgb(); d.fit(Ftr[m], (Ytr[m] == k).astype(int)); dets.append(d)
    t0 = time.perf_counter()
    for d in dets:
        probs.append(d.predict_proba(Fte)[:, 1])
    inf_sep = (time.perf_counter() - t0) / len(Fte) * 1000
    P = np.vstack(probs).T
    ps = np.where(P.max(1) > 0.5, P.argmax(1) + 1, 0)
    pbin = (ps > 0).astype(int)
    p, r, f, _ = precision_recall_fscore_support(yb_te, pbin, average="binary", zero_division=0)
    out["separate"] = dict(det_p=p, det_r=r, det_f1=f, fpr=pbin[yb_te == 0].mean(), acc=accuracy_score(Yte, ps),
                           macro_f1=f1_score(Yte, ps, average="macro"),
                           per_class=f1_score(Yte, ps, average=None, labels=range(5)).tolist(),
                           multi_fire=(((P > 0.5).sum(1)) > 1)[yb_te == 0].mean(),
                           size_kb=size_kb(dets), inf_ms=inf_sep, pred=ps)

    # 3) unified pipeline: gate (normal vs attack) then 4-class classifier on attack windows
    gate = xgb(); gate.fit(Ftr, (Ytr > 0).astype(int))
    ma = Ytr > 0
    clf = xgb(4); clf.fit(Ftr[ma], Ytr[ma] - 1)
    t0 = time.perf_counter()
    g = gate.predict(Fte)
    pu = np.zeros(len(Fte), dtype=int)
    if g.sum():
        pu[g == 1] = clf.predict(Fte[g == 1]) + 1
    inf_uni = (time.perf_counter() - t0) / len(Fte) * 1000
    pbin = (pu > 0).astype(int)
    p, r, f, _ = precision_recall_fscore_support(yb_te, pbin, average="binary", zero_division=0)
    out["unified"] = dict(det_p=p, det_r=r, det_f1=f, fpr=pbin[yb_te == 0].mean(), acc=accuracy_score(Yte, pu),
                          macro_f1=f1_score(Yte, pu, average="macro"),
                          per_class=f1_score(Yte, pu, average=None, labels=range(5)).tolist(),
                          size_kb=size_kb([gate, clf]), inf_ms=inf_uni, pred=pu)
    out["cm_unified"] = confusion_matrix(Yte, pu, labels=range(5)).tolist()
    out["cm_separate"] = confusion_matrix(Yte, ps, labels=range(5)).tolist()

    # McNemar on correct / incorrect (unified vs separate)
    cu, cs = pu == Yte, ps == Yte
    tbl = [[int((cu & cs).sum()), int((cu & ~cs).sum())], [int((~cu & cs).sum()), int((~cu & ~cs).sum())]]
    out["mcnemar_p"] = float(mcnemar(tbl, exact=False, correction=True).pvalue)
    out["mcnemar_tbl"] = tbl
    out["n_test"] = int(len(Yte)); out["n_train"] = int(len(Ytr))
    out["class_counts_test"] = np.bincount(Yte, minlength=5).tolist()
    for k in ("separate", "unified", "detect_only"):
        out[k].pop("pred", None)
    return out


if __name__ == "__main__":
    seeds = [1, 2, 3, 4, 5]
    res = {"main": [run(s, 1.0) for s in seeds], "subtle": [run(s, 0.5) for s in seeds]}

    def conv(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        raise TypeError(type(o))
    json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "results.json", "w"), default=conv, indent=1)
    print("done")
