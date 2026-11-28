"""Intel Berkeley Research Lab sensor data (54 Mica2Dot motes, 28 Feb - 5 Apr 2004).

Source: http://db.csail.mit.edu/labdata/labdata.html  (data.txt.gz, mote_locs.txt in data/raw/)
Columns: date time epoch moteid temperature(C) humidity(%RH) light(lux) voltage(V)

We turn it into 1-minute series per mote and build "rooms" that mirror our hardware:
  layout "dht"  : two nearby motes -> [T_a, T_b, RH_a, RH_b]   (= NodeMCU + PICO-KIT with a DHT11 each)
  layout "temp4": four nearby motes -> [T_a, T_b, T_c, T_d]   (= the original 4-temperature design)
and keep only stretches where every stream of the room is present.

    python data/intel.py          # builds data/cache/intel_minutes.npz and prints the room inventory
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
RAW = os.path.join(HERE, "raw")
CACHE = os.path.join(HERE, "cache")
FS = 1440
MAX_INTERP = 10           # minutes: short gaps are interpolated, longer ones break the series
MIN_EPISODE_DAYS = 4.0    # 2 days commissioning + at least 2 days of monitoring
NEIGHBOUR_M = 6.0         # motes within this distance count as "the same room"


def load_minutes():
    """(motes, t0, T, H): per-mote 1-minute means, NaN where missing / invalid."""
    os.makedirs(CACHE, exist_ok=True)
    cache = os.path.join(CACHE, "intel_minutes.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["motes"], int(z["t0"]), z["T"], z["H"]
    import pandas as pd
    df = pd.read_csv(os.path.join(RAW, "data.txt.gz"), sep=r"\s+", header=None,
                     names=["date", "time", "epoch", "mote", "temp", "hum", "light", "volt"],
                     on_bad_lines="skip", engine="c")
    df = df.dropna(subset=["mote", "temp", "hum"])
    df["ts"] = pd.to_datetime(df.date + " " + df.time, errors="coerce", format="mixed")
    df = df.dropna(subset=["ts"])
    df["mote"] = df.mote.astype(int)
    # invalid readings: dying batteries produce >100 C / negative humidity; low voltage corrupts readings
    ok = df.temp.between(10, 40) & df.hum.between(5, 95) & ((df.volt >= 2.3) | df.volt.isna())
    df = df[ok & df.mote.between(1, 54)]
    df["minute"] = (df.ts.astype("int64") // 60_000_000_000).astype(np.int64)
    t0 = int(df.minute.min())
    n = int(df.minute.max()) - t0 + 1
    motes = np.sort(df.mote.unique())
    T = np.full((len(motes), n), np.nan)
    H = np.full((len(motes), n), np.nan)
    g = df.groupby(["mote", "minute"])[["temp", "hum"]].mean().reset_index()
    idx = {m: i for i, m in enumerate(motes)}
    rows = g.mote.map(idx).to_numpy()
    cols = (g.minute - t0).to_numpy()
    T[rows, cols] = g.temp.to_numpy()
    H[rows, cols] = g.hum.to_numpy()
    T, H = _interp(T), _interp(H)
    np.savez_compressed(cache, motes=motes, t0=t0, T=T, H=H)
    return motes, t0, T, H


def _interp(A):
    """Linear interpolation over gaps of at most MAX_INTERP minutes (motes report every ~31 s)."""
    A = A.copy()
    for r in range(A.shape[0]):
        x = A[r]
        ok = ~np.isnan(x)
        if ok.sum() < 2:
            continue
        idx = np.arange(len(x))
        filled = np.interp(idx, idx[ok], x[ok])
        # gap length for each missing minute
        gap = np.zeros(len(x), dtype=int)
        run = 0
        for i in range(len(x)):
            run = run + 1 if not ok[i] else 0
            gap[i] = run
        # propagate total run length backwards so the whole gap is judged by its length
        tot = gap.copy()
        for i in range(len(x) - 2, -1, -1):
            if tot[i] and tot[i + 1]:
                tot[i] = tot[i + 1]
        x[(~ok) & (tot <= MAX_INTERP) & (idx > idx[ok][0]) & (idx < idx[ok][-1])] = filled[(~ok) & (tot <= MAX_INTERP) & (idx > idx[ok][0]) & (idx < idx[ok][-1])]
        A[r] = x
    return A


def mote_xy():
    xy = {}
    with open(os.path.join(RAW, "mote_locs.txt")) as f:
        for line in f:
            p = line.split()
            if len(p) == 3:
                xy[int(p[0])] = (float(p[1]), float(p[2]))
    return xy


def episodes(X, min_days=MIN_EPISODE_DAYS):
    """Contiguous stretches where all rows of X are present -> list of (start, end)."""
    ok = ~np.isnan(X).any(0)
    out, i, n = [], 0, len(ok)
    while i < n:
        if not ok[i]:
            i += 1; continue
        j = i
        while j < n and ok[j]:
            j += 1
        if j - i >= min_days * FS:
            out.append((i, j))
        i = j
    return out


def rooms(layout="dht", max_rooms=None):
    """List of dicts {motes, X (4 x n), kinds, start} for every usable episode of nearby motes.
    Each mote is used in at most one room per layout so rooms are independent."""
    motes, t0, T, H = load_minutes()
    xy = mote_xy()
    idx = {m: i for i, m in enumerate(motes)}
    cand = [m for m in motes if m in xy]
    dist = lambda a, b: float(np.hypot(xy[a][0] - xy[b][0], xy[a][1] - xy[b][1]))
    used, out = set(), []
    k = 2 if layout == "dht" else 4
    # greedy: closest groups first
    groups = []
    if k == 2:
        for i, a in enumerate(cand):
            for b in cand[i + 1:]:
                if dist(a, b) <= NEIGHBOUR_M:
                    groups.append((dist(a, b), (a, b)))
    else:
        for a in cand:
            near = sorted((dist(a, b), b) for b in cand if b != a)[:3]
            if near[-1][0] <= NEIGHBOUR_M * 1.5:
                g = tuple(sorted([a] + [b for _, b in near]))
                spread = max(dist(p, q) for p in g for q in g)
                groups.append((spread, g))
    for _, g in sorted(set(groups)):
        if used & set(g):
            continue
        rows = [idx[m] for m in g]
        X = np.vstack([T[rows], H[rows]]) if layout == "dht" else T[rows]
        eps = episodes(X)
        if not eps:
            continue
        used |= set(g)
        for a, b in eps:
            out.append(dict(motes=tuple(int(m) for m in g), X=X[:, a:b], start=t0 + a,
                            kinds=["temp", "temp", "hum", "hum"] if layout == "dht" else ["temp"] * 4,
                            dist_m=round(max(dist(p, q) for p in g for q in g), 1)))
        if max_rooms and len({r["motes"] for r in out}) >= max_rooms:
            break
    return out


if __name__ == "__main__":
    for lay in ("dht", "temp4"):
        rs = rooms(lay)
        days = sum(r["X"].shape[1] for r in rs) / FS
        print(f"layout {lay}: {len({r['motes'] for r in rs})} rooms, {len(rs)} episodes, {days:.0f} room-days")
        for r in rs[:40]:
            print(f"   motes {r['motes']} ({r['dist_m']} m)  {r['X'].shape[1] / FS:.1f} days")
