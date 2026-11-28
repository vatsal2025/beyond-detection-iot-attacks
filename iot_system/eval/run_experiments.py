"""All offline experiments for the report. Results -> eval/results/experiments.json and eval/results/REPORT.md

    python eval/run_experiments.py            # everything (about 30-60 min on a laptop)
    python eval/run_experiments.py --quick    # 3 tuning configs, fewer conditions (smoke test)

Protocol
  * Episodes: commission the room model on the first 2 days (clean), inject attacks afterwards,
    windows of 60 min every 30 min, boundary windows dropped (pilot rule).
  * Splits: leave-groups-out 5-fold CV. A group is one simulated room (seed) or one Intel mote group,
    so a test room is never seen in training (= deploying in a new room).
  * Equal tuning (RQ2 fairness): unified and separate get the SAME random-search budget over the SAME
    grid, tuned only on the training folds (inner group split), selected by macro F1.
"""
import argparse, json, os, sys, time
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "data"))
from common import pe, FS, CLASSES, DEVICE_FEATS, ART, RoomModel           # noqa: E402
from research import (build_episode, quantize, Unified, Separate, threshold_baseline, scores, sample_configs,  # noqa: E402
                      model_kb, LAYOUTS)
import intel                                                                 # noqa: E402

OUT = os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)


# ------------------------------------------------------------------ data
def collect(source, layout="temp4", profile="raw", mode="pairwise", threat="independent", size=1.0, reps=1):
    """-> list of (group, F, Y, S)"""
    data = []
    if source == "sim":
        for seed in range(1, 6):
            rng = np.random.default_rng(seed)
            X = pe.simulate(rng)
            for r in range(reps):
                F, Y, S = build_episode(X, LAYOUTS["temp4"], np.random.default_rng(seed * 100 + r), mode=mode,
                                        threat=threat, size=size)
                data.append((f"sim{seed}", F, Y, S))
        return data
    for i, room in enumerate(intel.rooms(layout)):
        X = quantize(room["X"], room["kinds"], profile)
        for r in range(reps):
            F, Y, S = build_episode(X, room["kinds"], np.random.default_rng(1000 + 17 * i + r), mode=mode,
                                    threat=threat, size=size)
            data.append((str(room["motes"]), F, Y, S))
    return data


def folds(data, k=5, seed=0):
    groups = sorted({d[0] for d in data})
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    fid = {g: i % k for i, g in enumerate(groups)}
    return [([d for d in data if fid[d[0]] != f], [d for d in data if fid[d[0]] == f]) for f in range(k)]


def stack(ds):
    return (np.vstack([d[1] for d in ds]), np.concatenate([d[2] for d in ds]), np.concatenate([d[3] for d in ds]))


def tune(train, system, configs):
    """Inner split of the training groups: pick the config with the best validation macro F1."""
    tr, va = folds(train, k=4, seed=1)[0]
    Ftr, Ytr, _ = stack(tr)
    Fva, Yva, _ = stack(va)
    best = None
    for c in configs:
        f1 = scores(Yva, system(**c).fit(Ftr, Ytr).predict(Fva))["macro_f1"]
        if best is None or f1 > best[0]:
            best = (f1, c)
    return best[1]


def cv(data, systems, configs=None, k=5):
    """Outer leave-groups-out CV. systems: {name: class}. configs=None -> default params (no tuning)."""
    res = {n: dict(y=[], p=[], params=[], kb=[]) for n in systems}
    res["threshold"] = dict(y=[], p=[])
    for train, test in folds(data, k):
        Ftr, Ytr, _ = stack(train)
        Fte, Yte, _ = stack(test)
        for n, cls in systems.items():
            params = tune(train, cls, configs) if configs else {}
            m = cls(**params).fit(Ftr, Ytr)
            res[n]["y"].append(Yte); res[n]["p"].append(m.predict(Fte))
            res[n]["params"].append(params); res[n]["kb"].append(model_kb(m.boosters()))
        res["threshold"]["y"].append(Yte); res["threshold"]["p"].append(threshold_baseline(Ftr, Ytr, Fte))
    out = {}
    for n, r in res.items():
        y, p = np.concatenate(r["y"]), np.concatenate(r["p"])
        sc = scores(y, p)
        if n == "threshold":                       # detection only: report detection metrics
            sc = {k: sc[k] for k in ("det_recall", "det_precision", "false_alarm")}
        else:
            sc["params"] = r["params"]; sc["model_kb"] = float(np.mean(r["kb"]))
            sc["_y"], sc["_p"] = y, p
        out[n] = sc
    if "unified" in out and "separate" in out:
        y = out["unified"]["_y"]
        cu, cs = out["unified"]["_p"] == y, out["separate"]["_p"] == y
        tbl = [[int((cu & cs).sum()), int((cu & ~cs).sum())], [int((~cu & cs).sum()), int((~cu & ~cs).sum())]]
        out["mcnemar_p"] = float(mcnemar(tbl, exact=False, correction=True).pvalue)
        out["n_test"] = int(len(y))
        out["class_counts"] = np.bincount(y, minlength=5).tolist()
    for n in list(out):
        if isinstance(out[n], dict):
            out[n].pop("_y", None); out[n].pop("_p", None)
    return out


# ------------------------------------------------------------------ experiments
def transfer_sim_to_intel():
    """The deployed simulation-trained edge model, unchanged, on real Intel rooms (4 temperatures)."""
    import xgboost as xgb
    g, c = xgb.Booster(), xgb.Booster()
    g.load_model(os.path.join(ART, "edge_gate.ubj")); c.load_model(os.path.join(ART, "edge_clf.ubj"))
    F, Y, _ = stack(collect("intel", "temp4", "raw", "pairwise"))
    pa = g.inplace_predict(F)
    p = np.zeros(len(F), dtype=int)
    m = pa > 0.5
    if m.any():
        p[m] = c.inplace_predict(F[m]).argmax(1) + 1
    return scores(Y, p)


def device_tier(profile):
    """Own-data stuck self-check (depth-3 tree, 4 own features) per stream kind, leave-groups-out."""
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.metrics import f1_score
    data = collect("intel", "dht", profile, "joint", "independent")
    out = {}
    for kind, streams in (("temp", (0, 1)), ("hum", (2, 3))):
        ys, ps = [], []
        for train, test in folds(data):
            Ftr, Ytr, Str = stack(train)
            Fte, Yte, Ste = stack(test)
            a, b = np.isin(Str, streams), np.isin(Ste, streams)
            t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Ftr[a][:, DEVICE_FEATS], Ytr[a] == 1)
            ys.append(Yte[b] == 1); ps.append(t.predict(Fte[b][:, DEVICE_FEATS]))
        y, p = np.concatenate(ys), np.concatenate(ps)
        out[kind] = dict(stuck_f1=float(f1_score(y, p)), false_alarm=float(p[~y].mean()), recall=float(p[y].mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    configs = sample_configs(3 if a.quick else 8, np.random.default_rng(42))
    both = {"unified": Unified, "separate": Separate}
    R = {"configs": configs, "protocol": __doc__}

    def log(name, res):
        R[name] = res
        u, s = res.get("unified", {}), res.get("separate", {})
        print(f"[{time.time() - t0:5.0f}s] {name:42s} unified {u.get('macro_f1', float('nan')):.3f}  "
              f"separate {s.get('macro_f1', float('nan')):.3f}  p={res.get('mcnemar_p', float('nan')):.3g}", flush=True)
        json.dump(R, open(os.path.join(OUT, "experiments.json"), "w"), indent=1, default=float)

    # RQ1/RQ2 on simulation and on real Intel data, both systems tuned with equal budget
    log("sim_temp4_pairwise", cv(collect("sim"), both, configs))
    log("intel_temp4_raw_pairwise", cv(collect("intel", "temp4", "raw", "pairwise"), both, configs))
    for prof in (["dht11"] if a.quick else ["raw", "dht11"]):
        for threat in ("independent", "single"):
            log(f"intel_dht_{prof}_joint_{threat}", cv(collect("intel", "dht", prof, "joint", threat), both, configs))
    # neighbour model choice for the hardware layout (default params)
    log("intel_dht_raw_pairwise_independent", cv(collect("intel", "dht", "raw", "pairwise"), {"unified": Unified}))
    # sensor resolution sweep (default params, unified)
    for prof in ("raw", "ds18b20", "dht11_dec", "dht11"):
        log(f"resolution_{prof}", cv(collect("intel", "dht", prof, "joint", "single"), {"unified": Unified}))
    # attack size sweep at DHT11 resolution
    for size in ((1.0, 2.0) if a.quick else (0.5, 1.0, 2.0, 3.0)):
        log(f"size_x{size}_dht11", cv(collect("intel", "dht", "dht11", "joint", "single", size), {"unified": Unified}))
    R["transfer_sim_model_to_intel_temp4"] = transfer_sim_to_intel()
    print("transfer:", round(R["transfer_sim_model_to_intel_temp4"]["macro_f1"], 3))
    R["device_tier"] = {p: device_tier(p) for p in ("raw", "dht11")}
    print("device tier:", R["device_tier"])
    R["seconds"] = time.time() - t0
    json.dump(R, open(os.path.join(OUT, "experiments.json"), "w"), indent=1, default=float)
    write_report(R)
    print(f"done in {time.time() - t0:.0f}s -> eval/results/REPORT.md")


def write_report(R):
    pc = lambda r: " / ".join(f"{v:.2f}" for v in r["per_class"])
    L = ["# Offline results", "", "Generated by `eval/run_experiments.py`. Classes: " + ", ".join(CLASSES) + ".",
         "Leave-rooms-out 5-fold CV; unified and separate tuned with the same budget "
         f"({len(R['configs'])} random configurations, inner group split).", "",
         "## Unified vs separate (RQ1 / RQ2)", "",
         "| Condition | Unified macro F1 | Separate macro F1 | McNemar p | Unified per-class F1 | Threshold det. recall / FA |",
         "|---|---|---|---|---|---|"]
    for k, v in R.items():
        if isinstance(v, dict) and "unified" in v and "separate" in v:
            th = v.get("threshold", {})
            L.append(f"| {k} | {v['unified']['macro_f1']:.3f} | {v['separate']['macro_f1']:.3f} | {v['mcnemar_p']:.3g} | "
                     f"{pc(v['unified'])} | {th.get('det_recall', 0):.2f} / {th.get('false_alarm', 0):.3f} |")
    L += ["", "## Hardware layout (2× DHT11 → T_A, T_B, RH_A, RH_B), unified pipeline, default parameters", "",
          "| Condition | Macro F1 | Per-class F1 | Detection recall | False alarm |", "|---|---|---|---|---|"]
    for k, v in R.items():
        if isinstance(v, dict) and "unified" in v and "separate" not in v:
            u = v["unified"]
            L.append(f"| {k} | {u['macro_f1']:.3f} | {pc(u)} | {u['det_recall']:.2f} | {u['false_alarm']:.3f} |")
    t = R.get("transfer_sim_model_to_intel_temp4")
    if t:
        L += ["", "## Simulation-trained edge model applied unchanged to real Intel rooms", "",
              f"Macro F1 {t['macro_f1']:.3f} (per class {pc(t)}), detection recall {t['det_recall']:.2f}, "
              f"false alarm {t['false_alarm']:.3f}."]
    d = R.get("device_tier")
    if d:
        L += ["", "## Device tier: own-data stuck self-check (depth-3 tree)", "", "| Resolution | Stream | Stuck F1 | Recall | False alarm |",
              "|---|---|---|---|---|"]
        for p, v in d.items():
            for kind, x in v.items():
                L.append(f"| {p} | {kind} | {x['stuck_f1']:.3f} | {x['recall']:.2f} | {x['false_alarm']:.3f} |")
    open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
