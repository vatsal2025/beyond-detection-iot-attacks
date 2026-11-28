"""Train the deployable FINAL edge model: exactly the 'ours_all_fa2' model of the published comparison
(eval/compare_baselines.py), on all 38 Intel rooms at DHT11 resolution, 1 reading per minute.

Hyper-parameters and the false-alarm-capped gate threshold are chosen with the same tune() as in the
comparison (inner split of the rooms, best macro F1 with false alarms <= 2 %).

    python eval/train_edge_final.py   # -> artifacts/edge_{gate,clf}_final.ubj + edge_model_meta_final.json
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "data"), HERE]
import compare_baselines as cb                                  # noqa: E402
from research import sample_configs, PROFILES                   # noqa: E402
from common import ART, CLASSES, WIN, STRIDE, FS                # noqa: E402

PROFILE = "dht11"


def main():
    data = cb.collect("intel", "dht", PROFILE, "independent")
    params = cb.tune(data, cb.OursAllFA, sample_configs(8, np.random.default_rng(42)))
    m = cb.OursAllFA(**params).fit(data)
    m.m.gate.get_booster().save_model(os.path.join(ART, "edge_gate_final.ubj"))
    m.m.clf.get_booster().save_model(os.path.join(ART, "edge_clf_final.ubj"))
    y = cb.arr(data, "y")
    meta = dict(version=3, profile="final", source="intel_dht_dht11_independent, all rooms", model="ours_all_fa2",
                n_features=35, classes=CLASSES, win=WIN, stride=STRIDE, lags=5, comm_samples=cb.COMM,
                sample_period_s=86400 // FS, resolution=PROFILES[PROFILE], kinds=["temp", "temp", "hum", "hum"],
                gate_threshold=float(params["thr"]), params={k: (v if isinstance(v, (int, float)) else str(v))
                                                           for k, v in params.items()},
                n_train_windows=int(len(y)), class_counts=np.bincount(y, minlength=5).tolist())
    json.dump(meta, open(os.path.join(ART, "edge_model_meta_final.json"), "w"), indent=1)
    print(meta)


if __name__ == "__main__":
    main()
