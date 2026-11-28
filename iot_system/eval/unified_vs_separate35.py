"""Unified gate + classifier vs four separate one-vs-normal detectors, both on the FINAL 35 features, equal tuning
budget, leave-rooms-out folds (same data and folds as compare_baselines.py).

    python eval/unified_vs_separate35.py   -> eval/results/unified_vs_separate35.json
"""
import json, os, sys
import numpy as np
from statsmodels.stats.contingency_tables import mcnemar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "data"), HERE]
import compare_baselines as cb                                           # noqa: E402
from research import Unified, Separate, scores, sample_configs          # noqa: E402

CONDS = [("sim_temp4", ("sim",)), ("intel_dht_raw_independent", ("intel", "dht", "raw", "independent")),
         ("intel_dht_raw_single", ("intel", "dht", "raw", "single")),
         ("intel_dht_dht11_independent", ("intel", "dht", "dht11", "independent")),
         ("intel_dht_dht11_single", ("intel", "dht", "dht11", "single"))]


def tune(train, cls, cfgs):
    tr, va = cb.folds(train, k=4, seed=1)[0]
    Xt, yt, Xv, yv = cb.arr(tr, "all"), cb.arr(tr, "y"), cb.arr(va, "all"), cb.arr(va, "y")
    return max(cfgs, key=lambda c: scores(yv, cls(**c).fit(Xt, yt).predict(Xv))["macro_f1"])


def main():
    out = {}
    for name, args in CONDS:
        data = cb.collect(*args)
        cfgs = sample_configs(8, np.random.default_rng(42))
        Y, P = [], {"unified": [], "separate": []}
        for train, test in cb.folds(data):
            Y.append(cb.arr(test, "y"))
            for k, cls in (("unified", Unified), ("separate", Separate)):
                c = tune(train, cls, cfgs)
                P[k].append(cls(**c).fit(cb.arr(train, "all"), cb.arr(train, "y")).predict(cb.arr(test, "all")))
        y = np.concatenate(Y)
        pu, ps = np.concatenate(P["unified"]), np.concatenate(P["separate"])
        a, b = pu == y, ps == y
        tbl = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
        out[name] = dict(unified=scores(y, pu), separate=scores(y, ps),
                         mcnemar_p=float(mcnemar(tbl, exact=False, correction=True).pvalue), n_test=int(len(y)))
        print(f"{name:32s} unified {out[name]['unified']['macro_f1']:.3f}  separate {out[name]['separate']['macro_f1']:.3f}"
              f"  p={out[name]['mcnemar_p']:.3g}", flush=True)
        json.dump(out, open(os.path.join(HERE, "results", "unified_vs_separate35.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
