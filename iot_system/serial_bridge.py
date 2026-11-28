"""GATEWAY: USB-serial -> MQTT bridge for the Arduino PIR node (node C).

The Arduino has no network interface. The gateway reads its serial lines and republishes them,
aggregated per clock minute, on plant/<room>/occupancy:
    {"t": <epoch minute>, "occ": 0|1, "events": <motion onsets in that minute>}
The Arduino's start-up benchmark of the on-device self-check (BENCH line) is saved to
artifacts/live/arduino_bench.json and published once, retained, on plant/<room>/occupancy/bench.

    python serial_bridge.py                  # auto-detect the Arduino's COM port
    python serial_bridge.py --port COM5
    python serial_bridge.py --simulate       # no Arduino: office-hours occupancy pattern (demo / tests)
"""
import argparse, json, os, random, time

from common import T_OCC, LIVE, mqtt_client

ARDUINO_VIDS = {0x2341, 0x2A03}   # genuine Arduino first; pass --port for CH340 / FTDI clones (the ESP boards use those too)


def find_port():
    from serial.tools import list_ports
    ports = list(list_ports.comports())
    for p in ports:
        if p.vid in ARDUINO_VIDS:
            return p.device
    raise SystemExit("no Arduino found; pass --port COMx (ports: " + ", ".join(p.device for p in ports) + ")")


class Aggregator:
    """Collects motion state per clock minute."""

    def __init__(self, publish):
        self.publish = publish
        self.minute = int(time.time() // 60)
        self.state = 0
        self.occ = 0
        self.events = 0

    def motion(self, v):
        if v and not self.state:
            self.events += 1
        self.state = v
        self.occ |= v

    def tick(self):
        m = int(time.time() // 60)
        if m != self.minute:
            self.publish({"t": self.minute, "occ": int(self.occ or self.state), "events": self.events})
            self.minute, self.occ, self.events = m, self.state, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()

    cli = mqtt_client("bridge-arduino", connect=False)
    cli.connect_async(*cli._iot_target, keepalive=30)
    cli.loop_start()
    sent = {"n": 0}

    def pub(obj):
        cli.publish(T_OCC, json.dumps(obj, separators=(",", ":")), qos=1)
        sent["n"] += 1
        print(f"[bridge] minute {obj['t']}: occupied={obj['occ']} events={obj['events']}")

    agg = Aggregator(pub)
    if a.simulate:
        print("[bridge] simulated PIR (no Arduino)")
        rng = random.Random(1)
        while True:
            hour = time.localtime().tm_hour
            p = 0.35 if 9 <= hour < 18 else 0.02
            agg.motion(int(rng.random() < p / 6))
            agg.tick()
            time.sleep(10)

    import serial
    port = a.port or find_port()
    print(f"[bridge] reading Arduino on {port} @ {a.baud}")
    while True:
        try:
            with serial.Serial(port, a.baud, timeout=1) as ser:
                while True:
                    line = ser.readline().decode("ascii", "ignore").strip()
                    agg.tick()
                    if not line:
                        continue
                    f = line.split(",")
                    if f[0] == "M" and len(f) >= 2:
                        agg.motion(int(f[1]))
                    elif f[0] == "H" and len(f) >= 2:
                        agg.motion(int(f[1]))
                    elif f[0] == "BENCH" and len(f) >= 5:
                        bench = {"mcu": "ATmega328P @16 MHz", "features_us": float(f[1]), "tree_us": float(f[2]),
                                 "free_sram_bytes": int(f[3]), "stream_state_bytes": int(f[4]), "measured": time.time()}
                        with open(os.path.join(LIVE, "arduino_bench.json"), "w") as fh:
                            json.dump(bench, fh, indent=1)
                        cli.publish(T_OCC + "/bench", json.dumps(bench), qos=1, retain=True)
                        print(f"[bridge] Arduino self-check benchmark: {bench}")
                    elif f[0] == "HELLO":
                        print(f"[bridge] {line}")
        except Exception as e:                    # unplugged / port busy: keep retrying
            print(f"[bridge] serial error: {e}; retrying in 3 s")
            time.sleep(3)


if __name__ == "__main__":
    main()
