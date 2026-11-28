"""Re-check the slide 7 number: temperature prediction error, pairwise (pilot) vs joint room model,
on the Intel rooms in the hardware layout (2 temp + 2 humidity). Fit on the first 2 days, test on the rest."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import RoomModel
from data.intel import rooms

COMM = 2 * 1440
res = {"pairwise": {"mae": [], "std": []}, "joint": {"mae": [], "std": []}}
for r in rooms("dht"):
    X = r["X"]
    if X.shape[1] < COMM + 1440:
        continue
    Xc, Xt = X[:, :COMM], X[:, COMM:]
    for mode in ("pairwise", "joint"):
        m = RoomModel.fit(Xc, mode=mode)
        for s in (0, 1):                                 # the two temperature streams
            e = Xt[s] - m.expected(Xt, s)
            res[mode]["mae"].append(float(np.mean(np.abs(e))))
            res[mode]["std"].append(float(np.std(e)))
out = {k: {"episodes_x_streams": len(v["mae"]), "mean_abs_error_C": round(float(np.mean(v["mae"])), 3),
           "median_abs_error_C": round(float(np.median(v["mae"])), 3),
           "error_std_C": round(float(np.mean(v["std"])), 3)} for k, v in res.items()}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "results", "room_model_error.json"), "w"), indent=1)
