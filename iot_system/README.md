# IoT deployment of the unified attack pipeline

The pilot (`../pilot_experiment.py`) ran offline on data that had already been collected.
This folder turns it into a running IoT system: sensor nodes stream over MQTT, an edge
gateway classifies attacks live, and a cloud service shows the fleet and pushes model updates.

```
 DEVICE (x4 sensor nodes)          EDGE (gateway in the room)                 CLOUD
 ┌──────────────────────┐  MQTT    ┌──────────────────────────────┐  MQTT    ┌──────────────────────┐
 │ read temp 1/min       │ ───────▶ │ align 4 streams, fill gaps    │ ───────▶ │ fleet dashboard       │
 │ on-device tree (81 B) │  raw     │ neighbour residuals           │ alerts + │ live scoring          │
 │ → STUCK self-check    │ readings │ XGBoost gate → 4-class clf    │ summaries│ attack console (lab)  │
 └──────────────────────┘          │ event-based alerts            │ ◀─────── │ retrain + OTA push    │
                                   └──────────────────────────────┘  models  └──────────────────────┘
```

## Where does each part run, and why

| Tier | What runs there | Why it runs there |
|---|---|---|
| **Device** (ESP32 / sim node) | 9-node decision tree on its own last 60 readings → STUCK self-check | Uses only its own data, ~81 bytes, fits even an Arduino Uno. Catches a frozen sensor without any network. |
| **Edge** (gateway, Raspberry Pi class) | Full unified pipeline: neighbour residuals + gate + classifier | The features compare each sensor with its **neighbours**. One node cannot see the others; the gateway sees all of them at the same minute, with no WAN round trip. |
| **Cloud** | Dashboard, scoring, retraining (`train_models.py`), OTA model push | Needs history across gateways and more compute, but not real-time. Gets only alerts and summaries, never raw readings. |

### Numbers behind the choice (`python train_models.py` → `artifacts/placement_report.json`)

| Placement | Data it can see | Macro F1 | Replay F1 | Spoof F1 | Model size | Latency per 30-min step |
|---|---|---|---|---|---|---|
| Device only | own readings | 0.66 | 0.24 | 0.22 | 81 B (stuck check) | µs on MCU |
| **Edge** | all 4 sensors | **0.88** | 0.73 | 0.78 | 668 KB (lite: 161 KB, F1 0.87) | 1.7 ms (laptop CPU) |
| Cloud | all 4 sensors after WAN | 0.88 | 0.73 | 0.78 | any | 1.7 ms + ~100 ms WAN RTT (assumed) |

* Device-only cannot catch replay and spoof (F1 ≈ 0.2): replayed or offset data looks normal on its own;
  you only see the attack when you compare with the neighbours. This is why the classifier sits at the edge.
* Cloud gets the same accuracy as the edge, but must receive every raw reading (0.47 MB/day per room)
  and adds a WAN round trip. If the link drops, detection stops.

### Live run (20 simulated days, 4 sensors, seed 42, `artifacts/live/live_report.json`)

| | |
|---|---|
| Readings streamed into the edge | 115,200 (8.6 MB) |
| Uplink edge → cloud | 627 messages, 179 KB → **97.9% less WAN traffic** than cloud-only |
| Attack events detected | **113 / 113**, correct type for 112 |
| Detection delay | median 27 min, 90th pct 64 min (window = 60 min, step = 30 min) |
| False alarms on fully clean windows | 2.0% |
| Macro F1, pilot rule (boundary windows dropped) | 0.874 (offline pilot: 0.85 – 0.88) |
| Macro F1, **all** windows incl. attack edges | 0.808 (first number the pilot could not measure) |
| Edge inference | 1.7 ms per step for all 4 sensors |

Live testing also answered two pilot limitations: boundary windows are kept, and detection delay is measured.

## Run it

```
pip install paho-mqtt amqtt flask xgboost scikit-learn statsmodels
python train_models.py          # cloud training job: models + placement report + device_tree.h
python run_demo.py              # broker + cloud + edge + 4 nodes, opens http://127.0.0.1:5000
```

* `--speed 60` simulated minutes per real second (default; 1 day = 24 s). Edge commissions on the first 2 days.
* On the dashboard: launch an attack on any sensor and watch the edge flag it; push the lite model over OTA.
* `--no-auto` turns off the scheduled attacks so only your manual ones happen.

## Files

| File | Tier |
|---|---|
| `sensor_fleet.py` | Device: 4 MQTT clients, on-device self-check, attack injection |
| `firmware/esp32_node/esp32_node.ino` + `device_tree.h` | Device: real ESP32 + DS18B20 node, same topic and payload (not yet flashed) |
| `edge_gateway.py` | Edge: commissioning, stream alignment, pipeline, alerts, OTA |
| `cloud_dashboard.py`, `dashboard.html` | Cloud: dashboard, scoring, attack console, OTA push |
| `train_models.py` | Cloud: training + tier placement study |
| `broker.py` | Local MQTT broker (use Mosquitto on a real gateway) |
| `common.py` | Topics, features (same maths as the pilot) |

## Still to do

* Flash 2–4 ESP32 nodes and run one real room next to the simulated ones; measure on-device timing.
* Run `edge_gateway.py` on a Raspberry Pi and report its latency and memory.
* Put the pipeline on the public IoT dataset by replaying it through `sensor_fleet.py`.
* MQTT over TLS with per-device credentials (now anonymous, local only).
* Note: the simulated attacks are applied on the node, so the device self-check sees them. A man-in-the-middle
  attack after the node would only be visible at the edge, which is another reason the classifier sits there.
