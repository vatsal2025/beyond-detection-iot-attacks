"""Shared research code: attack injection, windowed features, labels, the unified and separate pipelines.

Same maths as pilot_experiment.py, but for series of any length and any 4 streams
(4 temperatures, or 2 temperatures + 2 humidities as in the hardware build), so the
simulation, the Intel Berkeley Lab data and our own recordings all go through one code path.
"""
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from xgboost import XGBClassifier

from common import pe, WIN, STRIDE, FS, N_SENS, window_features

# Attack size per stream kind. Temperature matches the pilot (spoof 0.6-2 degC, drift 1-3 degC);
# humidity is scaled so an attack is a similar share of normal variation (spoof 1.5-5 %RH, drift 2.5-7.5 %RH).
KIND_SCALE = {"temp": 1.0, "hum": 2.5}
# Sensor resolution profiles: (temperature step, humidity step); None = keep raw.
PROFILES = {"raw": (None, None), "ds18b20": (0.0625, 0.1), "dht11_dec": (0.1, 1.0), "dht11": (1.0, 1.0)}
LAYOUTS = {"dht": ["temp", "temp", "hum", "hum"], "temp4": ["temp"] * 4}


def quantize(X, kinds, profile):
    step_t, step_h = PROFILES[profile]
    X = X.copy()
    for s, k in enumerate(kinds):
        step = step_t if k == "temp" else step_h
        if step:
            X[s] = np.round(X[s] / step) * step
    return X


def inject(x, rng, scale=1.0, frac=0.2, start=FS, kind_types=(1, 2, 3, 4), gap=(120, 900), length=(90, 300),
           min_delay=120, tail=300):
    """pe.inject for any series length. Attacks only after `start` (commissioning stays clean).
    gap / length / min_delay (in samples) can be shortened for fast-sampled hardware recordings."""
    n = len(x)
    x = x.copy()
    lab = np.zeros(n, dtype=int)
    budget = int(frac * (n - start))
    used, t = 0, start
    while used < budget and t < n - tail:
        t += int(rng.integers(*gap))
        L = int(rng.integers(*length))
        t1, t2 = t, min(t + L, n)
        if t1 >= n:
            break
        k = int(rng.choice(kind_types))
        if k == 1:
            x[t1:t2] = x[t1]
        elif k == 2:
            if t1 <= min_delay + 1:
                k = 3                                   # not enough history to replay: use a spoof instead
                x[t1:t2] = x[t1:t2] + rng.uniform(0.6, 2.0) * scale * rng.choice([-1, 1])
                lab[t1:t2] = k
                used += t2 - t1
                t = t2
                continue
            d = int(rng.integers(min_delay, min(FS, t1)))
            x[t1:t2] = x[t1 - d:t2 - d]
        elif k == 3:
            x[t1:t2] = x[t1:t2] + rng.uniform(0.6, 2.0) * scale * rng.choice([-1, 1])
        else:
            total = rng.uniform(1.0, 3.0) * scale * rng.choice([-1, 1])
            x[t1:t2] = x[t1:t2] + total * np.arange(t2 - t1) / (t2 - t1)
        lab[t1:t2] = k
        used += t2 - t1
        t = t2
    return x, lab


def stream_features(X, coefs, s, first=0):
    """10 features for every window of stream s starting at `first` (stride 30)."""
    nb = pe.expected(X, coefs, s)
    starts = np.arange(first, X.shape[1] - WIN + 1, STRIDE)
    return np.array([window_features(X[s, a:a + WIN], nb[a:a + WIN]) for a in starts]), starts


def window_labels(lab, starts, mode="pilot"):
    out = []
    for a in starts:
        seg = lab[a:a + WIN]
        vals, cnt = np.unique(seg, return_counts=True)
        top = vals[np.argmax(cnt)]
        if top != 0 and cnt.max() / WIN >= 0.5:
            out.append(top)
        elif (seg == 0).all():
            out.append(0)
        else:
            out.append(-1 if mode == "pilot" else 0)
    return np.array(out)


def inject_room(X, kinds, rng, start, size=1.0, frac=0.2, threat="independent"):
    """threat='independent': every stream attacked on its own schedule (pilot design, overlaps happen).
    threat='single': one compromised stream at a time (how the lab experiment is run)."""
    Xa, labs = X.copy(), np.zeros_like(X, dtype=int)
    if threat == "independent":
        for s, k in enumerate(kinds):
            Xa[s], labs[s] = inject(X[s], rng, KIND_SCALE[k] * size, frac, start=start)
        return Xa, labs
    t, n = start, X.shape[1]
    while t < n - 300:
        t += int(rng.integers(120, 900))
        s0 = int(rng.integers(len(kinds)))
        xa, la = inject(X[s0], np.random.default_rng(int(rng.integers(1 << 30))), KIND_SCALE[kinds[s0]] * size,
                        frac, start=t)
        nz = np.nonzero(la)[0]
        if not len(nz):
            break
        a, e = nz[0], nz[0]
        while e < n and la[e] == la[a]:
            e += 1
        Xa[s0, a:e], labs[s0, a:e] = xa[a:e], la[a:e]
        t = e
    return Xa, labs


def build_episode(X, kinds, rng, comm=2 * FS, size=1.0, frac=0.2, mode="pairwise", threat="independent",
                  return_model=False):
    """One deployment episode: commission on the first `comm` clean minutes (RoomModel), inject attacks after,
    return features / labels / stream index of every post-commissioning window (boundary windows dropped)."""
    from common import RoomModel
    rm = RoomModel.fit(X[:, :comm], mode)
    Xa, labs = inject_room(X, kinds, rng, comm, size, frac, threat)
    Fw, starts = rm.series_features(Xa, first=comm)          # (n_windows, n_streams, n_feat)
    F, Y, S = [], [], []
    for s in range(X.shape[0]):
        y = window_labels(labs[s], starts)
        F.append(Fw[:, s, :]); Y.append(y); S.append(np.full(len(y), s))
    F, Y, S = np.vstack(F), np.concatenate(Y), np.concatenate(S)
    keep = Y >= 0
    out = (F[keep], Y[keep], S[keep])
    return out + (rm,) if return_model else out


# ------------------------------------------------------------------ models
DEFAULT = dict(n_estimators=100, max_depth=4, learning_rate=0.1, subsample=0.9, min_child_weight=1)
GRID = dict(n_estimators=[50, 100, 200, 400], max_depth=[2, 3, 4, 6], learning_rate=[0.05, 0.1, 0.2],
            subsample=[0.8, 1.0], min_child_weight=[1, 5])


def xgb(nc=2, n_jobs=4, **p):
    kw = dict(DEFAULT, **p, n_jobs=n_jobs, verbosity=0, tree_method="hist")
    if nc > 2:
        kw.update(objective="multi:softprob", num_class=nc)
    return XGBClassifier(**kw)


def sample_configs(n, rng):
    keys = list(GRID)
    out = [dict(DEFAULT)]
    while len(out) < n:
        c = {k: GRID[k][int(rng.integers(len(GRID[k])))] for k in keys}
        if c not in out:
            out.append(c)
    return out


def balanced(y):
    """Sample weights so every class carries the same total weight (attacks are rare in real data)."""
    vals, cnt = np.unique(y, return_counts=True)
    w = {v: len(y) / (len(vals) * c) for v, c in zip(vals, cnt)}
    return np.array([w[v] for v in y])


class Unified:
    """Gate (normal vs attack) then a 4-class classifier on the windows the gate flags."""
    name = "unified"

    def __init__(self, balance=False, n_jobs=4, **p):
        self.p, self.balance = dict(p, n_jobs=n_jobs), balance

    def fit(self, F, Y):
        yb = (Y > 0).astype(int)
        self.gate = xgb(2, **self.p).fit(F, yb, sample_weight=balanced(yb) if self.balance else None)
        m = Y > 0
        self.clf = xgb(4, **self.p).fit(F[m], Y[m] - 1, sample_weight=balanced(Y[m]) if self.balance else None)
        return self

    def predict(self, F):
        g = self.gate.predict(F)
        p = np.zeros(len(F), dtype=int)
        if g.sum():
            p[g == 1] = self.clf.predict(F[g == 1]) + 1
        return p

    def boosters(self):
        return [self.gate, self.clf]


class Separate:
    """Four one-vs-normal detectors; the most confident detector above 0.5 names the attack."""
    name = "separate"

    def __init__(self, balance=False, **p):
        self.p, self.balance = p, balance

    def fit(self, F, Y):
        self.dets = []
        for k in range(1, 5):
            m = (Y == 0) | (Y == k)
            yk = (Y[m] == k).astype(int)
            self.dets.append(xgb(2, **self.p).fit(F[m], yk, sample_weight=balanced(yk) if self.balance else None))
        return self

    def predict(self, F):
        P = np.vstack([d.predict_proba(F)[:, 1] for d in self.dets]).T
        return np.where(P.max(1) > 0.5, P.argmax(1) + 1, 0)

    def boosters(self):
        return self.dets


def threshold_baseline(Ftr, Ytr, Fte):
    """Detect-only: max |residual| above the 99th percentile of clean training windows."""
    st = lambda F: np.maximum(np.abs(F[:, 2]), np.abs(F[:, 3]))
    tau = np.percentile(st(Ftr)[Ytr == 0], 99)
    return (st(Fte) > tau).astype(int)


def scores(y, p):
    yb, pb = y > 0, p > 0
    return dict(acc=float(accuracy_score(y, p)),
                macro_f1=float(f1_score(y, p, average="macro", labels=range(5), zero_division=0)),
                per_class=[float(v) for v in f1_score(y, p, average=None, labels=range(5), zero_division=0)],
                det_recall=float((pb & yb).sum() / max(yb.sum(), 1)),
                det_precision=float((pb & yb).sum() / max(pb.sum(), 1)),
                false_alarm=float((pb & ~yb).sum() / max((~yb).sum(), 1)))


def model_kb(boosters):
    return sum(len(b.get_booster().save_raw("ubj")) for b in boosters) / 1024
