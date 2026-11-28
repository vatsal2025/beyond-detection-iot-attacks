# Hardware run

Sample period 3 s (fast test), window 60 samples = 3 min. 668 aligned samples (668 with all 4 streams).

| Stream | Range (1st–99th percentile) |
|---|---|
| temp A (NodeMCU) | 25.0 – 29.8 |
| temp B (PICO-KIT) | 22.3 – 25.3 |
| humidity A (NodeMCU) | 6.0 – 10.0 |
| humidity B (PICO-KIT) | 42.0 – 51.1 |

## Attacks (lab mode, one stream at a time)

| Stream | Attack | Length | Detected | Named as (majority of alarm windows) | Also seen | Delay |
|---|---|---|---|---|---|---|
| temp B (PICO-KIT) | spoof | 60 samples | yes | spoof ✓ | spoof | 27.0 s |
| humidity B (PICO-KIT) | drift | 90 samples | yes | drift ✓ | drift, replay, stuck | 57.0 s |
| humidity B (PICO-KIT) | replay | 60 samples | no | – | – | – s |
| temp A (NodeMCU) | spoof | 60 samples | yes | replay | replay, spoof | 87.0 s |
| temp A (NodeMCU) | stuck | 60 samples | yes | stuck ✓ | replay, stuck | 87.0 s |

**4/5 detected, 3/5 named correctly.**

Windows scored: 240; accuracy 0.717; macro F1 (classes present) 0.396; detection recall 0.58; false alarms on clean windows 0.209.

## System

* Device → edge latency: median 912.0 ms, p95 1001.4 ms (Wi-Fi + MQTT, NTP clocks)
* Edge inference: 1.784 ms per step for all 4 streams (laptop CPU)
* Readings in: 2636 (267598 B); upstream: 30 msgs (13641 B) → 94.9% less WAN traffic than sending raw readings
* Lost (sequence gaps): 0, duplicates: 0, late: 0, sensor errors: 0, filled samples: 0, node reboots: 0

## Device tier: the model on cheap nodes

| | NodeMCU v3 (ESP8266, node A) | ESP32-PICO-KIT (node B) | Arduino Uno (ATmega328P, node C) |
|---|---|---|---|
| CPU / RAM | 80 MHz, 1 core, 80 KB RAM | 240 MHz, 2 cores, 320 KB RAM | 16 MHz, 2 KB SRAM |
| Job | DHT11 (T + RH), stuck self-check, OLED, Wi-Fi/MQTT, lab attacks | DHT11 (T + RH), stuck self-check, Wi-Fi/MQTT, lab attacks | PIR, stuck self-check benchmark, USB serial |
| Firmware image | 303 KB of 1 MB flash | 997 KB of 1.25 MB app partition | 5.8 KB of 32 KB flash |
| Static RAM | 45.4 KB of 80 KB (56%) | 99.5 KB of 320 KB (30%) | 596 B of 2 KB (29%) |
| Free heap while running | 31352 B | 180548 B | 1440 B |
| Stuck self-check (4 features + 9-node tree, 60 samples) | 661 µs | 177, 178 µs | 4.25 ms + 4.9 µs |
| Self-check model size | 81 B per stream kind | 81 B per stream kind | 81 B |
| Sample period (target 3 s) | 2.95 ± 0.34 s | 3.000 ± 0.010 s | event-driven |
| Payload per reading | ~85 B JSON (protocol v2) | ~85 B JSON | 1 line / event |

## Edge tier (laptop gateway)

* Edge gateway process: 4.9% of one CPU core, 119.3 MB RAM (XGBoost gate + 4-class classifier, 696 KB model); whole stack incl. broker, dashboard, bridge: 375 MB
* Fits a Raspberry Pi 4 class gateway (1–8 GB RAM) with large margin; the lite model is 159 KB
