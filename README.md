# Beyond Detection: Naming Sensor Attacks on Low-Cost IoT Nodes

Code, firmware, experiments and paper for detecting **and naming** attacks on low-cost IoT sensor streams
(stuck, replay, spoof, drift) with a room model learned on site, running on an ESP32 edge node.

Vatsal Saxena, Shruti Sharma. Shiv Nadar University.

Paper: [`paper/Beyond_Detection_IEEE_Paper.pdf`](paper/Beyond_Detection_IEEE_Paper.pdf)
(IEEEtran LaTeX source in [`paper/latex`](paper/latex)).

## Main result

Same data, attacks and leave-rooms-out folds for every method (Intel Berkeley Lab data, rooms never seen in
training). Naming macro F1 / detection F1:

| Method | Intel, unseen rooms | Intel, DHT11 resolution | Simulated rooms | Intel, same rooms |
|---|---|---|---|---|
| **Ours (final, 35 features, false alarms capped at 2%)** | **0.668 / 0.754** | **0.537 / 0.632** | **0.879 / 0.928** | **0.745 / 0.814** |
| Seba-style [1] | 0.625 / 0.706 | 0.447 / 0.502 | 0.712 / 0.784 | 0.632 / 0.717 |
| CAFD-style [3] | 0.588 / 0.653 | 0.471 / 0.534 | 0.813 / 0.860 | 0.655 / 0.706 |
| Jan-style [2] | 0.306 / 0.329 | 0.329 / 0.312 | 0.441 / 0.412 | - |
| GDN-style (detects only) | - / 0.455 | - / 0.420 | - / 0.615 | - |
| USAD-style (detects only) | - / 0.418 | - / 0.364 | - / 0.539 | - |

Every McNemar test against a re-implemented method favours our model (p at most 3.4e-12). Baselines are light
re-implementations of each paper's core idea, not the authors' code. Full tables: `iot_system/eval/results/BASELINES.md`.

The full model runs on an ESP32-PICO-KIT with on-device commissioning. Its C code gives the same decision as the
Python model on 36,274 of 36,276 real windows (`iot_system/test_edge_e2e.py`). Firmware: 1.23 MB flash, 215 KB RAM free.

## Layout

```
pilot_experiment.py            simulated room + pilot features
iot_system/
  common.py, research.py       room model, features, unified / separate models
  edge35.py                    reference for the final edge features (mirrored in C)
  eval/compare_baselines.py    head-to-head with the published methods  -> eval/results/baselines.json
  eval/run_experiments.py      unified vs separate, resolution, transfer -> eval/results/experiments.json
  eval/train_edge_final.py     deployable final model (Intel, DHT11 resolution)
  export_edge_c.py             XGBoost -> C (firmware/esp32_edge/edge_model.h) + 5,000-input check
  test_edge_e2e.py             firmware C code vs Python on all 38 Intel recording periods
  build_esp32_edge.py          arduino-cli build of the edge firmware
  firmware/esp32_edge          ESP32 edge node (commissioning, 35 features, gate + classifier)
  firmware/esp32_node          ESP8266 / ESP32 sensor node (copy config.example.h to config.h)
  firmware/arduino_pir         Arduino Uno + PIR node
  edge_gateway.py, cloud_dashboard.py, broker.py   laptop gateway / cloud used in the live runs
  artifacts/live/run1..3       recorded hardware runs
paper/                         paper source, figures, build script
```

## Reproduce

```
pip install -r iot_system/requirements.txt
# Intel Lab data: put data.txt.gz and mote_locs.txt from http://db.csail.mit.edu/labdata/labdata.html in iot_system/data/raw/
cd iot_system
python eval/run_experiments.py          # about 10 min
python eval/compare_baselines.py        # about 40 min
python eval/train_edge_final.py && python export_edge_c.py --profile final && python test_edge_e2e.py
python build_esp32_edge.py              # needs arduino-cli with the esp32 core
cd ../paper && python make_figs.py && python build_paper.py
```

All random seeds are fixed.

## References

[1] A. M. Seba et al., Discover Applied Sciences, 2024. [2] S. U. Jan et al., Information Sciences, 2021.
[3] U. Saeed et al., CAFD, Sensors, 2021. GDN: A. Deng and B. Hooi, AAAI 2021. USAD: J. Audibert et al., KDD 2020.
