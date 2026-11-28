# Results summary — Beyond Detection: classifying IoT sensor attacks on a device / edge / cloud system

Details: `REPORT.md` (offline experiments), `HARDWARE.md` (hardware run), JSON next to them.

## 1. Offline: does unified classification work, and is it better than separate detectors? (RQ1, RQ2)
Leave-rooms-out 5-fold CV; unified and separate pipelines tuned with the same budget.

| Data | Unified macro F1 | Separate macro F1 | McNemar p |
|---|---|---|---|
| Simulated room, 4 temperature sensors | **0.868** | 0.824 | 6.7e-14 |
| Intel Berkeley Lab (real), 4 temperature motes | **0.686** | 0.675 | 0.18 |
| Intel, hardware layout (2× T + 2× RH), raw resolution | **0.637** | 0.628 | 1.4e-10 |
| Intel, hardware layout at DHT11 resolution | **0.581** | 0.567 | 1.8e-5 |

* The unified pipeline names the attack type at least as well as four separate detectors, using one gate + one classifier.
* Real data is harder than simulation (0.87 → 0.64–0.69): real sensor relationships drift, which hides small offset (spoof) attacks.
* For the 2-temperature + 2-humidity layout a joint room model (each stream predicted from all others) plus 4
  "which stream is attacked" isolation features beats the pilot's pairwise-median model (0.637 vs 0.607).
* Sensor resolution matters: stuck-sensor detection drops from F1 0.95 (raw) to 0.08–0.18 at DHT11 resolution, because
  coarse readings already sit flat for long stretches; drift detection stays ≥ 0.94.
* A model trained only on simulation and applied unchanged to real rooms reaches macro F1 0.47 with 60% false alarms:
  commissioning and training on real data are required.

## 2. Hardware: the full pipeline running on cheap IoT devices
NodeMCU (ESP8266) + ESP32-PICO-KIT with DHT11s, Arduino Uno + PIR, laptop edge gateway (MQTT broker, classifier),
cloud dashboard. Fast test: one sample every 3 s, 120-sample commissioning, 5 scripted lab attacks.

| Attack (one stream at a time) | Detected | Type |
|---|---|---|
| Spoof −3 °C on temperature A | yes, 99 s | labelled drift |
| Drift +10 %RH on humidity B | yes, 189 s | **correct** |
| Spoof −3 °C on temperature B | yes, 153 s | **correct** |
| Stuck on temperature B | no | – |
| Replay on humidity A | no | – |

3 of 5 attacks detected, 2 with the correct type. This matches the offline DHT11-resolution results: stuck is the
hardest class at DHT11 resolution, and humidity A stayed at a constant 7 %RH, so replaying its past readings
produces the same signal.

### Improving the live result (runs 2 and 3)
Diagnosis of run 1: the shipped model was trained on 1-reading-per-minute data (window = 1 h); the fast test samples
every 3 s (window = 3 min), where DHT11 readings barely move, and two attacks targeted streams that never changed.

| | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| Model | Intel-trained (dht11_dec) | room-calibrated on own recording | + noise floor = sensor resolution, 2× calibration data |
| Decision every | 30 samples | 10 samples, 2-window vote | 10 samples, 2-window vote |
| Attack targets | fixed plan | where the attack changes the signal | same as run 2 |
| **Detected** | 3/5 | **5/5** | 4/5 |
| **Named correctly** (majority of alarm windows) | 2/5 | 2/5 | **3/5** |
| First-alarm delay | 99–189 s | 15–285 s | **27–87 s** |
| False alarms on clean windows | 18% | 23% | 21% |

* Calibrating on the room's own data at the deployment time scale is what moves the result (detection 3/5 → 5/5,
  naming 2/5 → 3/5, faster alarms). Room-specific calibration is a commissioning step, like learning the neighbour
  relations.
* Spoof, drift and stuck are named correctly when they change the signal. **Replay is the hard class**: replaying 20
  minutes of a slowly changing DHT11 humidity signal looks like normal readings (calibrated recall 0.23–0.39 at 3 s
  sampling), and spoof vs replay is the main confusion. With 5 attacks per run, one attack = 20 points; the per-window
  numbers are the more stable measure.
* False alarms stay around 20% at 3-minute windows; the real deployment pace (1 reading/min, 1-hour windows) gave
  2% on clean windows in the simulated live run.

| Tier | Where it runs | Measured |
|---|---|---|
| Device — NodeMCU (ESP8266, 80 KB RAM) | DHT11 sampling, stuck self-check, OLED, Wi-Fi/MQTT | self-check **661 µs**, 31 KB heap free, 56% static RAM, 303 KB firmware |
| Device — ESP32-PICO (320 KB RAM) | same, without OLED | self-check **177 µs**, 180 KB heap free, sample period 3.000 ± 0.010 s |
| Device — Arduino Uno (2 KB SRAM) | PIR + self-check benchmark | features 4.25 ms + tree 4.9 µs, 1.4 KB SRAM free |
| Network | Wi-Fi + MQTT (QoS 1) | device → edge latency median **0.99 s**, p95 1.2 s; 0 lost, 0 duplicate packets |
| Edge (laptop) | alignment, room model, XGBoost gate + classifier | **2.4–3.5 ms** per step for 4 streams, 4.9% of one core, 119 MB RAM |
| Cloud | dashboard, scoring, OTA | receives alerts + summaries only: **97.7% less WAN traffic** than raw readings |

The stuck self-check model is 81 bytes and runs in under 1 ms even on the cheapest board, while the multi-sensor
classifier needs the edge, where every stream is visible. That split — tiny own-data checks on the node, the
neighbour-based classifier on the gateway, reporting and model updates in the cloud — is the system's answer to
"where should the algorithm run?".

## 3. Can the 5-attack lab plan reach 5/5 on real data? (Intel rooms, `eval/event_test.py`)
The exact hardware attack plan (spoof T_A +3 C, drift RH_B +10 %RH, stuck T_A, replay RH_B, spoof T_B -3 C), replayed
325 times on 24 real Intel rooms the model never saw (leave-rooms-out), at the real pace (1 reading/min, 1-hour window),
decisions every 10 min. An attack is NAMED when the majority of its alarm decisions has the right type.

| Model | Resolution | Avg detected / 5 | Avg named / 5 | All 5 detected | All 5 detected **and** named | False alarm |
|---|---|---|---|---|---|---|
| Deployed Intel model | DHT11 (0.1 C) | 4.0 | 2.1 | 29% | 0% | 1.5% |
| + training covers attack sizes up to ~4 C | DHT11 | 4.0 | 2.8 | 27% | 3% | 1.3% |
| + spoof-vs-replay residual-step features | DHT11 | **4.1** | **3.4** | 30% | **7%** | 1.3% |
| same | full resolution | **4.7** | **3.5** | **72%** | **14%** | 2.8% |

Per attack (DHT11, final model): drift 100% detected / 100% named; spoof 91–96% / 62–67%; replay 79% / 68%;
stuck 45% / 44% (100% / 100% at full resolution).

* **5/5 on both is possible but not reliable** with this method and these sensors: it happens in 7% of trials at DHT11
  resolution and 14% at full resolution. Detection of 4–5 of 5 and naming of 3–4 of 5 is the typical outcome.
* What limits it: (1) the DHT11's coarse temperature steps hide stuck sensors (45% vs 100% at full resolution);
  (2) spoof and replay look alike when a replay comes from a time with a different level; the residual-step features
  (a spoof keeps the sensor's step-to-step changes in line with its neighbours, a replay does not) cut this confusion
  but do not remove it.
* Two fixes found here are general and kept: train on the attack sizes you expect to face, and add the residual-step
  features (`RES_STEP=1`, experimental; the deployed edge models still use the 14-feature set).
