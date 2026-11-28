"""Reference implementation of the FINAL edge model's inputs (35 features per stream), written the way the
ESP32 computes them: everything comes from a commissioning period of clean readings plus a rolling buffer of the
last WIN + LAGS readings. The C firmware (firmware/esp32_edge/edge_features.h) mirrors this file line by line and
export_edge_c.py checks that both give the same features and the same decisions.

Features per stream (same definitions as eval/compare_baselines.py):
  0-13  room model: 10 residual / own-window features + 4 isolation features (common.RoomModel, joint mode)
  14-28 window statistics on commissioning-standardised readings + context vs same-type neighbours (CAFD-style)
  29-34 statistics of the residual of a small forecaster of the stream from its own last 5 readings (Seba-style)
"""
import numpy as np
from common import RoomModel, WIN, step_corr

LAGS = 5
N_FEAT = 35


def run_stats(w):
    """Identical to compare_baselines.run_stats."""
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


def ridge(X, y, alpha=1.0):
    """sklearn Ridge(alpha) with intercept: centre, solve (Xc'Xc + aI) w = Xc'yc."""
    xm, ym = X.mean(0), y.mean()
    Xc, yc = X - xm, y - ym
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ yc)
    return w, float(ym - xm @ w)


class Commission:
    """Everything the edge learns from the clean commissioning readings Xc (n_streams, T)."""

    def __init__(self, Xc, kinds, mode="joint", floor=None):
        n = Xc.shape[0]
        self.n, self.kinds = n, list(kinds)
        if mode == "joint":
            # = RoomModel.fit (least squares with intercept), solved on centred data so that a stream which never
            # moved during commissioning gets weight 0 (as the ESP32 does); identical when all streams move
            m = Xc.mean(1)
            coefs = []
            for s in range(n):
                o = [j for j in range(n) if j != s]
                b = np.linalg.lstsq((Xc[o] - m[o, None]).T, Xc[s] - m[s], rcond=1e-12)[0]
                coefs.append(np.r_[b, m[s] - m[o] @ b])
            rm = RoomModel(mode, coefs, np.ones(n), n)
            sd = [max(float(np.std(Xc[s] - rm.expected(Xc, s))), 1e-3) for s in range(n)]
            self.rm = RoomModel(mode, coefs, sd, n)
        else:
            self.rm = RoomModel.fit(Xc, mode)
        if floor is not None:
            self.rm.apply_floor(floor)
        self.mu = Xc.mean(1)
        self.sd = Xc.std(1) + 1e-6
        if floor is not None:                 # a stream that sat still while commissioning: spread >= resolution
            self.sd = np.maximum(self.sd, np.asarray(floor, dtype=float))
        Z = (Xc - self.mu[:, None]) / self.sd[:, None]
        self.w, self.b = np.zeros((n, LAGS)), np.zeros(n)
        for s in range(n):
            L = np.stack([Z[s, LAGS - k - 1:Z.shape[1] - k - 1] for k in range(LAGS)], 1)   # col k = lag k+1
            self.w[s], self.b[s] = ridge(L, Z[s, LAGS:])
        self.same = [[j for j in range(n) if j != s and self.kinds[j] == self.kinds[s]] for s in range(n)]

    def features(self, B):
        """B: (n, WIN + LAGS) raw readings, oldest first -> (n, 35)."""
        Xw = B[:, LAGS:]
        F14 = self.rm.features(Xw)
        Z = (B - self.mu[:, None]) / self.sd[:, None]
        out = []
        for s in range(self.n):
            w = Z[s, LAGS:]
            if self.same[s]:
                nb = Z[self.same[s], LAGS:].mean(0)
                ctx = w - nb
                ds, dn = np.diff(w), np.diff(nb)
                corr = step_corr(ds, dn)
            else:
                ctx, corr = w * 0, 0.0
            pred = self.b[s] + sum(self.w[s, k] * Z[s, LAGS - k - 1:LAGS - k - 1 + WIN] for k in range(LAGS))
            err = w - pred
            rc = run_stats(ctx)
            cafd = run_stats(w) + [rc[0], rc[1], np.abs(ctx).max(), rc[4], corr]
            out.append(np.r_[F14[s], cafd, run_stats(err)[:6]])
        return np.array(out)

    def to_json(self):
        return dict(rm=self.rm.to_json(), mu=self.mu.tolist(), sd=self.sd.tolist(), w=self.w.tolist(),
                    b=self.b.tolist(), kinds=self.kinds)
