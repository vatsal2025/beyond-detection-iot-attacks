"""End-to-end check of the ESP32 edge code against the Python model, on real Intel rooms with injected attacks.

The C side runs the firmware's own files (firmware/esp32_edge/edge_features.h + edge_model.h), compiled for the
laptop with gcc: it commissions on the clean readings, then computes the 35 features and the decision of every
window. The Python side runs edge35.Commission + the XGBoost boosters + the same gate threshold.

    python test_edge_e2e.py [--profile final] [--rooms 38]
-> artifacts/edge_e2e_<profile>.json
"""
import argparse, json, os, subprocess, sys
import numpy as np
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "data"), os.path.join(HERE, "eval")]
from common import ART, WIN, STRIDE                                   # noqa: E402
from research import quantize, inject_room                           # noqa: E402
from edge35 import Commission, LAGS                                  # noqa: E402
import intel                                                         # noqa: E402

FW = os.path.join(HERE, "firmware", "esp32_edge")
KIND_ID = {"temp": 0, "hum": 1}

C_MAIN = r'''
#include <stdio.h>
#include <stdlib.h>
#include "../edge_features.h"
#include "../edge_model.h"
/* stdin: T n kinds[4]  then comm (4*T)  then series (4*n)  then nw starts */
int main(void) {
  int T, n, kinds[4], nw;
  if (scanf("%d %d %d %d %d %d", &T, &n, &kinds[0], &kinds[1], &kinds[2], &kinds[3]) != 6) return 1;
  float *Xc = malloc(sizeof(float) * 4 * T), *S = malloc(sizeof(float) * 4 * n);
  for (int i = 0; i < 4 * T; i++) scanf("%f", &Xc[i]);
  for (int i = 0; i < 4 * n; i++) scanf("%f", &S[i]);
  ef_comm_t C; ef_commission(&C, Xc, T, NULL, kinds);
  scanf("%d", &nw);
  static float B[EF_NS][EF_BUF], F[EF_NS][EF_NF];
  for (int q = 0; q < nw; q++) {
    int a; scanf("%d", &a);
    for (int s = 0; s < 4; s++) for (int i = 0; i < EF_BUF; i++) B[s][i] = S[s * n + a - EF_LAGS + i];
    ef_features(&C, B, F);
    for (int s = 0; s < 4; s++) {
      float p, c; int k = edge_predict(F[s], &p, &c);
      printf("%d %.7g", k, p);
      for (int j = 0; j < EF_NF; j++) printf(" %.9g", F[s][j]);
      printf("\n");
    }
  }
  return 0;
}
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="final")
    ap.add_argument("--rooms", type=int, default=38)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(ART, f"edge_model_meta_{a.profile}.json")))
    thr, comm = meta["gate_threshold"], meta["comm_samples"]
    prof = "dht11" if a.profile == "final" else "raw"
    gate = xgb.Booster(); gate.load_model(os.path.join(ART, f"edge_gate_{a.profile}.ubj"))
    clf = xgb.Booster(); clf.load_model(os.path.join(ART, f"edge_clf_{a.profile}.ubj"))
    tmp = os.path.join(FW, "_host"); os.makedirs(tmp, exist_ok=True)
    open(os.path.join(tmp, "e2e.c"), "w").write(C_MAIN)
    subprocess.run(["gcc", "-O2", "-o", "e2e.exe", "e2e.c", "-lm"], cwd=tmp, check=True)
    same, dmax, rel, pdiff, n_dec, n_att = 0, 0.0, 0.0, 0.0, 0, 0
    flips = []
    for i, room in enumerate(intel.rooms("dht")[:a.rooms]):
        X = quantize(room["X"], room["kinds"], prof)
        Xa, _ = inject_room(X, room["kinds"], np.random.default_rng(777 + i), comm, 1.0, 0.2, "independent")
        # the edge holds readings as 32-bit floats (DHT library, UDP parsing), so both sides start from those values
        X, Xa = X.astype(np.float32).astype(float), Xa.astype(np.float32).astype(float)
        n = Xa.shape[1]
        starts = np.arange(comm, n - WIN + 1, STRIDE)
        Cm = Commission(X[:, :comm], room["kinds"], "joint", None)
        Fp = np.vstack([Cm.features(Xa[:, s - LAGS:s + WIN]) for s in starts])
        pa = gate.predict(xgb.DMatrix(Fp))
        pc = clf.predict(xgb.DMatrix(Fp)).reshape(len(Fp), 4)
        yp = np.where(pa > thr, pc.argmax(1) + 1, 0)
        inp = [f"{comm} {n} " + " ".join(str(KIND_ID[k]) for k in room["kinds"])]
        inp.append(" ".join(f"{v:.9g}" for v in X[:, :comm].ravel()))
        inp.append(" ".join(f"{v:.9g}" for v in Xa.ravel()))
        inp.append(f"{len(starts)} " + " ".join(map(str, starts)))
        out = subprocess.run([os.path.join(tmp, "e2e.exe")], input="\n".join(inp), capture_output=True, text=True,
                             check=True).stdout
        R = np.array([list(map(float, l.split())) for l in out.strip().splitlines()])
        yc, pcg, Fc = R[:, 0].astype(int), R[:, 1], R[:, 2:]
        same += int((yc == yp).sum()); n_dec += len(yp); n_att += int((yp > 0).sum())
        d = np.abs(Fc - Fp)
        dmax = max(dmax, float(d.max()))
        rel = max(rel, float((d / (np.abs(Fp) + 1e-3)).max()))
        pdiff = max(pdiff, float(np.abs(pcg - pa).max()))
        for j in np.nonzero(yc != yp)[0]:
            flips.append(dict(room=i, python=int(yp[j]), c=int(yc[j]), p_python=float(pa[j]), p_c=float(pcg[j])))
        print(f"room {i}: {len(yp)} decisions, agree {(yc == yp).mean():.4f}, max feature diff {d.max():.2e}", flush=True)
    res = dict(profile=a.profile, rooms=a.rooms, decisions=n_dec, attack_decisions_python=n_att,
               same_decision=same / n_dec, mismatches=n_dec - same, max_abs_feature_diff=dmax,
               max_rel_feature_diff=rel, max_gate_prob_diff=pdiff, gate_threshold=thr, mismatch_detail=flips[:20],
               note="C = firmware edge_features.h + edge_model.h compiled with gcc on the laptop (double features and "
                    "commissioning, 32-bit float readings on both sides); Python = edge35.Commission + XGBoost")
    json.dump(res, open(os.path.join(ART, f"edge_e2e_{a.profile}.json"), "w"), indent=1)
    print({k: v for k, v in res.items() if k != "mismatch_detail"})


if __name__ == "__main__":
    main()
