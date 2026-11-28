"""Head-to-head comparison with the closest published methods, re-implemented on OUR data and protocol.

    python eval/compare_baselines.py [--quick]

Every method sees exactly the same episodes, attacks, windows, labels and leave-rooms-out folds as our
pipeline (eval/run_experiments.py). Supervised methods get the same tuning budget (random search, inner
group split, selected by macro F1). Unsupervised detectors are trained on clean windows only and their
threshold is the one with the best detection F1 on the training windows (their best fair chance). Re-implementations follow the core idea of each paper with light models (see METHODS); they
are not the authors' code.

Results -> eval/results/baselines.json and eval/results/BASELINES.md
"""
import argparse, json, os, sys, time
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from statsmodels.stats.contingency_tables import mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, os.path.join(ROOT, "data"), HERE):
    sys.path.insert(0, p)
from common import pe, FS, WIN, STRIDE, RoomModel, step_corr                                 # noqa: E402
from research import quantize, inject_room, window_labels, Unified, scores, sample_configs, LAYOUTS  # noqa: E402
import intel                                                                       # noqa: E402

OUT = os.path.join(HERE, "results")
COMM = 2 * FS
LAGS = 5

METHODS = {
    "ours": "Ours: joint room model + 14 residual/isolation features, XGBoost gate + 4-class classifier",
    "ours_thr": "Ours, gate threshold chosen on inner validation rooms (same treatment as the detectors)",
    "ours_plus": "Ours + CAFD-style window statistics as extra inputs, gate threshold chosen on inner validation rooms",
    "cafd": "CAFD-style [3]: Extra-Trees on own-window statistics + context (difference to same-type neighbours)",
    "seba": "Seba-style [1]: per-sensor forecaster (own past), residual statistics, MLP classifier",
    "jan": "Jan-style [2]: autoencoder detector on own window + SVM diagnosis of detected windows",
    "usad": "USAD-style: autoencoder on all streams, trained on clean data only (detection only)",
    "gdn": "GDN-style: forecast each stream from all streams' recent past, deviation score (detection only)",
}


# ------------------------------------------------------------------ shared data
def run_stats(w):
    d = np.diff(w)
    flat = d == 0
    best = run = 1
    for f in flat:
        run = run + 1 if f else 1
        best = max(best, run)
    t = np.arange(len(w)) - (len(w) - 1) / 2
    if w.max() == w.min():                  # constant window: exact values, not floating-point noise
        return [float(w[0]), 0.0, w.min(), w.max(), 0.0, 0.0, best, flat.mean(), 0.0, 0.0]
    return [w.mean(), w.std(), w.min(), w.max(), (t @ (w - w.mean())) / (t @ t), w.max() - w.min(), best,
            flat.mean(), np.abs(d).mean(), w[-1] - w[0]]


def episode(X, kinds, rng, mode="joint", threat="independent", size=1.0):
    """Same episode as research.build_episode, plus everything the baselines need for the same windows."""
    n = X.shape[0]
    rm = RoomModel.fit(X[:, :COMM], mode)
    Xa, labs = inject_room(X, kinds, rng, COMM, size, 0.2, threat)
    Fw, starts = rm.series_features(Xa, first=COMM)
    mu, sd = X[:, :COMM].mean(1, keepdims=True), X[:, :COMM].std(1, keepdims=True) + 1e-6
    Z = (Xa - mu) / sd                                   # per-room standardisation from clean commissioning
    Zc = Z[:, :COMM]
    # per-sensor own-past forecaster (Seba-style) and all-streams forecaster (GDN-style), fitted on commissioning
    def lagmat(Zx, rows):
        return np.hstack([Zx[rows, LAGS - k - 1:Zx.shape[1] - k - 1].T for k in range(LAGS)])
    own_err, all_err, all_sd = np.zeros_like(Z), np.zeros_like(Z), np.zeros(n)
    for s in range(n):
        r1 = Ridge(1.0).fit(lagmat(Zc, [s]), Zc[s, LAGS:])
        own_err[s, LAGS:] = Z[s, LAGS:] - r1.predict(lagmat(Z, [s]))
        r2 = Ridge(1.0).fit(lagmat(Zc, list(range(n))), Zc[s, LAGS:])
        all_err[s, LAGS:] = Z[s, LAGS:] - r2.predict(lagmat(Z, list(range(n))))
        all_sd[s] = all_err[s, LAGS:COMM].std() + 1e-6
    same = {s: [j for j in range(n) if j != s and kinds[j] == kinds[s]] for s in range(n)}
    rows = []
    for s in range(n):
        y = window_labels(labs[s], starts)
        for i, a in enumerate(starts):
            if y[i] < 0:
                continue
            w = Z[s, a:a + WIN]
            ctx = w - Z[same[s], a:a + WIN].mean(0) if same[s] else w * 0
            ds, dn = np.diff(w), np.diff(Z[same[s], a:a + WIN].mean(0)) if same[s] else np.zeros(WIN - 1)
            corr = step_corr(ds, dn)
            raw, rc = run_stats(w), run_stats(ctx)
            rows.append(dict(
                y=int(y[i]), s=s, ours=Fw[i, s],
                cafd=np.array(raw + [rc[0], rc[1], np.abs(ctx).max(), rc[4], corr]),
                seba=np.array(raw + run_stats(own_err[s, a:a + WIN])[:6]),
                own=w[::2].copy(),                                   # own window, 30 points
                allw=Z[:, a:a + WIN:2].ravel().copy(),               # all streams, 4 x 30 points
                gdn=float(np.abs(all_err[s, a:a + WIN]).mean() / all_sd[s])))
    return rows


def collect(source, layout="dht", profile="raw", threat="independent"):
    data = []
    if source == "sim":
        for seed in range(1, 6):
            X = pe.simulate(np.random.default_rng(seed))
            data.append((f"sim{seed}", episode(X, LAYOUTS["temp4"], np.random.default_rng(seed * 100), "pairwise",
                                                threat)))
        return data
    for i, room in enumerate(intel.rooms(layout)):
        X = quantize(room["X"], room["kinds"], profile)
        mode = "joint" if layout == "dht" else "pairwise"
        data.append((str(room["motes"]), episode(X, room["kinds"], np.random.default_rng(1000 + 17 * i), mode, threat)))
    return data


def folds(data, k=5, seed=0):
    groups = sorted({d[0] for d in data})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    fid = {g: i % k for i, g in enumerate(groups)}
    return [([d for d in data if fid[d[0]] != f], [d for d in data if fid[d[0]] == f]) for f in range(k)]


def arr(ds, key):
    if key == "plus":                       # our 14 features + the 15 window statistics used by CAFD
        return np.hstack([arr(ds, "ours"), arr(ds, "cafd")])
    if key == "all":                        # + the 6 own-past forecaster residual statistics used by Seba
        return np.hstack([arr(ds, "ours"), arr(ds, "cafd"), arr(ds, "seba")[:, 10:]])
    v = [r[key] for _, rows in ds for r in rows]
    return np.array(v) if np.ndim(v[0]) == 0 else np.vstack(v)


# ------------------------------------------------------------------ methods
def tau99(score_clean):
    return float(np.percentile(score_clean, 99))


def tau_best(score, y):
    """Threshold with the best detection F1 on the TRAINING windows (gives detectors their best fair chance)."""
    yb = y > 0
    best = (-1, 0.0)
    for t in np.unique(np.percentile(score, np.linspace(50, 99.9, 120))):
        pb = score > t
        f = 2 * (pb & yb).sum() / max(pb.sum() + yb.sum(), 1)
        if f > best[0]:
            best = (f, float(t))
    return best[1]


class Ours:
    grid = None
    feat = "ours"
    thr_grid = None

    def __init__(self, thr=0.5, **p):
        self.m, self.thr = Unified(**p), thr

    def fit(self, tr):
        self.m.fit(arr(tr, self.feat), arr(tr, "y")); return self

    def score(self, te):
        return self.m.gate.predict_proba(arr(te, self.feat))[:, 1]

    def predict(self, te, pa=None):
        X = arr(te, self.feat)
        pa = self.m.gate.predict_proba(X)[:, 1] if pa is None else pa
        p = np.zeros(len(X), dtype=int)
        m = pa > self.thr
        if m.any():
            p[m] = self.m.clf.predict_proba(X[m]).argmax(1) + 1
        return p


class OursThr(Ours):
    """Ours with the gate threshold chosen on the inner validation rooms (like the detectors' thresholds)."""
    thr_grid = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class OursPlus(OursThr):
    """Ours + CAFD-style window statistics as extra inputs, gate threshold tuned on inner validation rooms."""
    feat = "plus"


class OursAll(OursThr):
    """Ours + CAFD-style window statistics + own-past forecaster residual statistics."""
    feat = "all"


FA_CAP = 0.02


class OursPlusFA(OursPlus):
    """OursPlus, threshold = best macro F1 subject to false alarms <= 2% on the inner validation rooms."""
    thr_grid = list(np.round(np.linspace(0.3, 0.98, 35), 3))
    fa_cap = FA_CAP


class OursAllFA(OursAll):
    thr_grid = list(np.round(np.linspace(0.3, 0.98, 35), 3))
    fa_cap = FA_CAP


class CAFD:
    grid = [dict(n_estimators=n, max_depth=d, min_samples_leaf=l) for n in (100, 300) for d in (None, 12)
            for l in (1, 5)]

    def __init__(self, **p):
        self.m = ExtraTreesClassifier(n_jobs=4, random_state=0, **p)

    def fit(self, tr):
        self.m.fit(arr(tr, "cafd"), arr(tr, "y")); return self

    def predict(self, te):
        return self.m.predict(arr(te, "cafd"))

    def score(self, te):
        return 1 - self.m.predict_proba(arr(te, "cafd"))[:, 0]


class Seba:
    grid = [dict(hidden_layer_sizes=h, alpha=a) for h in ((64,), (128, 64), (64, 32)) for a in (1e-4, 1e-3)][:6] + \
           [dict(hidden_layer_sizes=(128,), alpha=1e-3), dict(hidden_layer_sizes=(32,), alpha=1e-4)]

    def __init__(self, **p):
        self.m = make_pipeline(StandardScaler(), MLPClassifier(max_iter=300, early_stopping=True, random_state=0, **p))

    def fit(self, tr):
        self.m.fit(arr(tr, "seba"), arr(tr, "y")); return self

    def predict(self, te):
        return self.m.predict(arr(te, "seba"))

    def score(self, te):
        return 1 - self.m.predict_proba(arr(te, "seba"))[:, 0]


class Jan:
    grid = [dict(C=c, gamma=g, h=h) for c in (1, 10) for g in ("scale", 0.05) for h in (8, 16)]

    def __init__(self, C=1, gamma="scale", h=8):
        self.C, self.gamma, self.h = C, gamma, h

    def fit(self, tr):
        X, y = arr(tr, "own"), arr(tr, "y")
        Xc = X[y == 0]
        Xc = Xc[np.random.default_rng(0).choice(len(Xc), min(8000, len(Xc)), replace=False)]
        self.ae = MLPRegressor((self.h,), max_iter=200, random_state=0).fit(Xc, Xc)
        self.tau = tau_best(self._err(X), y)
        S, ya = arr(tr, "cafd")[y > 0][:, :10], y[y > 0]
        idx = np.random.default_rng(0).choice(len(S), min(6000, len(S)), replace=False)
        self.svm = make_pipeline(StandardScaler(), SVC(C=self.C, gamma=self.gamma)).fit(S[idx], ya[idx])
        return self

    def _err(self, X):
        return ((self.ae.predict(X) - X) ** 2).mean(1)

    def score(self, te):
        return self._err(arr(te, "own"))

    def predict(self, te):
        X = arr(te, "own")
        p = np.zeros(len(X), dtype=int)
        m = self._err(X) > self.tau
        if m.any():
            p[m] = self.svm.predict(arr(te, "cafd")[m][:, :10])
        return p


class USAD:
    grid = None

    def fit(self, tr):
        X, y, s = arr(tr, "allw"), arr(tr, "y"), arr(tr, "s")
        Xc = X[y == 0]
        Xc = Xc[np.random.default_rng(0).choice(len(Xc), min(8000, len(Xc)), replace=False)]
        self.ae = MLPRegressor((32, 8, 32), max_iter=200, random_state=0).fit(Xc, Xc)
        self.tau = tau_best(self._err(X, s), y)
        return self

    def _err(self, X, s):
        R = (self.ae.predict(X) - X) ** 2
        k = X.shape[1] // 4
        return np.array([R[i, s[i] * k:(s[i] + 1) * k].mean() for i in range(len(X))])

    def score(self, te):
        return self._err(arr(te, "allw"), arr(te, "s"))

    def predict(self, te):
        return (self._err(arr(te, "allw"), arr(te, "s")) > self.tau).astype(int)


class GDN:
    grid = None

    def fit(self, tr):
        y = arr(tr, "y")
        self.tau = tau_best(arr(tr, "gdn"), y)
        return self

    def score(self, te):
        return arr(te, "gdn")

    def predict(self, te):
        return (arr(te, "gdn") > self.tau).astype(int)


SYSTEMS = {"ours": Ours, "ours_thr": OursThr, "ours_plus": OursPlus, "ours_all": OursAll,
           "ours_plus_fa2": OursPlusFA, "ours_all_fa2": OursAllFA, "cafd": CAFD, "seba": Seba, "jan": Jan,
           "usad": USAD, "gdn": GDN}
OURS = {"ours", "ours_thr", "ours_plus", "ours_all", "ours_plus_fa2", "ours_all_fa2"}
NAMES = OURS | {"cafd", "seba", "jan"}


def tune(train, cls, configs):
    """Pick the config (and, for our tuned variants, the gate threshold) on an inner split of the TRAINING rooms."""
    if len(train) == 1:                     # same-rooms protocol: one pooled group -> random inner split
        rows = train[0][1]
        fid = np.random.default_rng(1).integers(0, 4, len(rows))
        tr = [("tr", [r for r, k in zip(rows, fid) if k])]
        va = [("va", [r for r, k in zip(rows, fid) if not k])]
    else:
        tr, va = folds(train, k=4, seed=1)[0]
    yv = arr(va, "y")
    cap = getattr(cls, "fa_cap", None)
    best = None
    for c in configs:
        m = cls(**c).fit(tr)
        if getattr(cls, "thr_grid", None):
            pa = m.score(va)
            for th in cls.thr_grid:
                m.thr = th
                sc = scores(yv, m.predict(va, pa))
                if cap is not None and sc["false_alarm"] > cap:
                    continue
                f1 = sc["macro_f1"]
                if best is None or f1 > best[0]:
                    best = (f1, dict(c, thr=th))
        else:
            f1 = scores(yv, m.predict(va))["macro_f1"]
            if best is None or f1 > best[0]:
                best = (f1, c)
    return best[1]


def recall_at_fa(y, s, fa):
    """Share of attack windows caught when every method is held to the same false-alarm rate."""
    yb = y > 0
    t = np.quantile(s[~yb], 1 - fa)
    return float((s[yb] > t).mean())


def roc_auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y > 0, s))


def det_f1(y, p):
    yb, pb = y > 0, p > 0
    tp = (yb & pb).sum()
    return float(2 * tp / max(yb.sum() + pb.sum(), 1))


def evaluate(data, budget, split="rooms"):
    """split='rooms': leave-rooms-out (ours). split='windows': random windows, same rooms in train and test
    (how most papers test)."""
    if split == "windows":
        rng = np.random.default_rng(0)
        allrows = [r for _, rows in data for r in rows]
        fid = rng.integers(0, 5, len(allrows))
        fl = [([("tr", [r for r, f in zip(allrows, fid) if f != k])], [("te", [r for r, f in zip(allrows, fid) if f == k])])
              for k in range(5)]
    else:
        fl = folds(data)
    res = {n: dict(y=[], p=[], params=[]) for n in SYSTEMS}
    for train, test in fl:
        for n, cls in SYSTEMS.items():
            if split == "windows" and n not in ("ours", "ours_plus", "ours_all", "ours_all_fa2", "cafd", "seba"):
                continue
            if cls.grid is None and n in OURS:
                cfgs = sample_configs(budget, np.random.default_rng(42))
            else:
                cfgs = (cls.grid or [{}])[:budget]
            params = tune(train, cls, cfgs) if (len(cfgs) > 1 or getattr(cls, "thr_grid", None)) else cfgs[0]
            m = cls(**params).fit(train)
            res[n]["y"].append(arr(test, "y")); res[n]["p"].append(m.predict(test)); res[n]["params"].append(params)
            res[n].setdefault("s", []).append(m.score(test))
    out = {}
    for n, r in res.items():
        if not r["y"]:
            continue
        y, p = np.concatenate(r["y"]), np.concatenate(r["p"])
        sc = scores(y, p)
        sc["det_f1"] = det_f1(y, p)
        s = np.concatenate(r["s"])
        sc["det_auc"] = roc_auc(y, s)
        for fa in (0.01, 0.02, 0.05):
            sc[f"recall_at_fa{int(fa * 100)}"] = recall_at_fa(y, s, fa)
        sc["names_attacks"] = n in NAMES
        if n not in NAMES:
            sc.pop("macro_f1"); sc.pop("per_class"); sc.pop("acc")
        sc["params"] = [{k: (str(v) if not isinstance(v, (int, float)) else v) for k, v in q.items()} for q in r["params"]]
        sc["_y"], sc["_p"] = y, p
        out[n] = sc
    # McNemar: ours vs each baseline. Namers: correct class; detectors: correct attack/normal decision.
    ref = "ours_all_fa2" if "ours_all_fa2" in out else "ours"     # tests are against our final model
    y = out[ref]["_y"]
    for n in out:
        if n == ref:
            continue
        if n in NAMES:
            a, b = out[ref]["_p"] == y, out[n]["_p"] == y
        else:
            a, b = (out[ref]["_p"] > 0) == (y > 0), (out[n]["_p"] > 0) == (y > 0)
        tbl = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
        out[n]["mcnemar_p_vs_ours"] = float(mcnemar(tbl, exact=False, correction=True).pvalue)
        out[n]["ours_right_they_wrong"], out[n]["they_right_ours_wrong"] = tbl[0][1], tbl[1][0]
    for n in out:
        out[n].pop("_y"); out[n].pop("_p")
    out["n_test"] = int(len(y))
    return out


def write_md(R):
    L = ["# Comparison with the closest published methods", "",
         "Generated by `eval/compare_baselines.py`. Same episodes, attacks, windows and leave-rooms-out folds for every "
         "method. Re-implementations of each paper's core idea, not the authors' code.", ""]
    for k, v in METHODS.items():
        L.append(f"* **{k}**: {v}")
    for cond, res in R.items():
        if cond in ("methods", "protocol") or not isinstance(res, dict) or "ours" not in res:
            continue
        L += ["", f"## {cond}  (test windows: {res['n_test']})", "",
              "| Method | Names attack? | Naming macro F1 | Detection F1 | Detection recall | False alarm | Det. AUC | "
              "Recall @1% FA | Recall @2% FA | Recall @5% FA | McNemar p vs ours |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for n in SYSTEMS:
            if n not in res:
                continue
            r = res[n]
            L.append(f"| {n} | {'yes' if r['names_attacks'] else 'no'} | "
                     f"{r['macro_f1']:.3f} | " if r["names_attacks"] else f"| {n} | no | n/a | ")
            g = lambda k: r.get(k, float("nan"))
            L[-1] += (f"{r['det_f1']:.3f} | {r['det_recall']:.3f} | {r['false_alarm']:.3f} | {g('det_auc'):.3f} | "
                      f"{g('recall_at_fa1'):.3f} | {g('recall_at_fa2'):.3f} | {g('recall_at_fa5'):.3f} | "
                      f"{r.get('mcnemar_p_vs_ours', float('nan')):.3g} |")
    open(os.path.join(OUT, "BASELINES.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    budget = 2 if a.quick else 8
    t0 = time.time()
    conds = [("intel_dht_raw_independent", ("intel", "dht", "raw", "independent"), "rooms"),
             ("intel_dht_dht11_independent", ("intel", "dht", "dht11", "independent"), "rooms"),
             ("sim_temp4", ("sim",), "rooms"),
             ("intel_dht_raw_independent_SAME_ROOMS", ("intel", "dht", "raw", "independent"), "windows")]
    path = os.path.join(OUT, "baselines.json")
    R = json.load(open(path)) if os.path.exists(path) and a.only else {}
    R["methods"], R["protocol"] = METHODS, __doc__
    cache = {}
    for name, args, split in conds:
        if a.only and a.only not in name:
            continue
        if args not in cache:
            cache[args] = collect(*args)
        R[name] = evaluate(cache[args], budget, split)
        r = R[name]
        line = "  ".join(f"{n}: name {r[n].get('macro_f1', float('nan')):.3f} det {r[n]['det_f1']:.3f}"
                         for n in SYSTEMS if n in r)
        print(f"[{time.time() - t0:5.0f}s] {name}: {line}", flush=True)
        json.dump(R, open(path, "w"), indent=1, default=float)
        write_md(R)
    print("done ->", path)


if __name__ == "__main__":
    main()
