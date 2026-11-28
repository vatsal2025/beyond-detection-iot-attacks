# Running the hardware experiment

Wiring: `docs/wiring_guide.html` (diagram + pin tables). Node A = NodeMCU v3 (ESP8266) + DHT11 + OLED,
Node B = ESP32-PICO-KIT + DHT11, Node C = Arduino Uno + PIR. Laptop 1 = edge gateway, laptop 2 = USB power.

## 1. Network
* Phone hotspot on the **2.4 GHz** band. Laptop 1 joins it. `ipconfig` → note the IPv4 address.
* `firmware/esp32_node/config.h` lists the known hotspots and the gateway address for each
  (`WIFI_SSIDS`, `WIFI_PASSES`, `MQTT_HOSTS`). Boards join whichever is in range.
  If laptop 1 gets a different IP, edit `MQTT_HOSTS` and reflash.

## 2. Flash (once per config change)
```
arduino-cli compile --fqbn esp8266:esp8266:nodemcuv2 --build-property "compiler.cpp.extra_flags=-DNODE=65" --output-dir firmware/build/nodeA firmware/esp32_node
arduino-cli upload  -p COM11 --fqbn esp8266:esp8266:nodemcuv2 --input-dir firmware/build/nodeA
arduino-cli compile --fqbn esp32:esp32:pico32 --build-property "compiler.cpp.extra_flags=-DNODE=66" --output-dir firmware/build/nodeB firmware/esp32_node
arduino-cli upload  -p COM13 --fqbn esp32:esp32:pico32 --input-dir firmware/build/nodeB
arduino-cli upload  -p COM12 --fqbn arduino:avr:uno firmware/arduino_pir
```
The PICO-KIT needs the Silicon Labs CP210x driver (Windows Update provides it).
`firmware/dht_diag` is a diagnostic sketch that tells a dead DHT11 from a wiring fault.

## 3. Run
```
python run_hardware.py                 # fast test: 3 s samples, 120-sample commissioning (6 min), then ~27 min of attacks
python run_hardware.py --no-attacks    # just monitor
python run_hardware.py --period-s 60 --commission-samples 2880   # real pace: 1/min, 2-day commissioning
```
Dashboard: http://127.0.0.1:5000. Starts broker (0.0.0.0:1883), cloud, edge (`--profile dht11_dec`),
the Arduino bridge and `lab_schedule.py` (spoof, drift, stuck, replay, spoof on single streams).

## 4. Results
* `artifacts/live/live_report.json` — live scoring (cloud), link statistics, lag
* `artifacts/live/edge.db` — every aligned reading, decision and upstream message
* `artifacts/live/arduino_bench.json` — on-device self-check timing on the ATmega328P
* `python eval/hardware_report.py` — summarises the run into `eval/results/HARDWARE.md`

## Notes
* DHT11 temperature arrives in 0.1 °C steps → model profile `dht11_dec`.
* The two DHT11 modules report different humidity levels (A ≈ 7 %RH, B ≈ 41 %RH); the room model learns each
  stream's own level during commissioning, so absolute calibration does not matter.
