"""DEVICE TIER: temperature sensor nodes publishing over MQTT (simulated ESP32s).

Each node is its own MQTT client and speaks exactly the protocol of firmware/esp32_node
(protocol v2: sid, boot, seq, t = minute timestamp, v, sc = on-device stuck self-check, q = sensor error),
with a retained online/offline status topic and a last-will message.
The physical room is simulated with the pilot's model; time is accelerated (--speed sim-minutes per second).

Attacks: scheduled ones (same generator as the pilot) after the commissioning period,
plus manual ones triggered over MQTT (lab/attacker/cmd), e.g. from the cloud dashboard.
True labels go out on a lab-only topic so the cloud can score the edge live;
the edge gateway never subscribes to it.

Network / device faults for testing the gateway (all off by default):
  --drop 0.02 --dup 0.01 --reorder 0.02 --sensor-error 0.005
  --reboot 1:4000          node 1 reboots at minute 4000 (new boot id, seq restarts)
  --offline 2:5000:5200    node 2 silent between minutes 5000 and 5200
  --skip 2                 do not simulate node 2 (a real ESP32 uses that id)
  --t-offset now           timestamps = real epoch minutes (like NTP-synced firmware)
"""
import argparse, json, random, time, threading
from collections import deque
import numpy as np

from common import (pe, N_SENS, WIN, STRIDE, FS, CLASSES, T_READING, T_DEV_STATUS, T_ATTACK_CMD, T_GT,
                    device_features, tree_predict, load_json, mqtt_client, make_reading)

FW = "sim-2.0"


class Node:
    def __init__(self, sid, tree):
        self.sid, self.tree = sid, tree
        st = T_DEV_STATUS.format(sid=sid)
        self.cli = mqtt_client(f"node-{sid}", will=(st, json.dumps({"sid": sid, "state": "offline"}), 1, True))
        self.cli.loop_start()
        self.hist = deque(maxlen=WIN)
        self.boot()

    def boot(self):
        self.boot_id = random.getrandbits(31)
        self.seq = 0
        self.sc = 0
        self.hist.clear()
        self.cli.publish(T_DEV_STATUS.format(sid=self.sid),
                         json.dumps({"sid": self.sid, "state": "online", "boot": self.boot_id, "fw": FW}), qos=1, retain=True)

    def reading(self, t, v, err=False):
        """Build one payload, like the firmware does once per minute."""
        if not err:
            self.hist.append(v)
            if len(self.hist) == WIN and (t + 1) % STRIDE == 0:      # on-device self-check every 30 min
                self.sc = int(tree_predict(self.tree, device_features(np.array(self.hist))))
        msg = make_reading(self.sid, t, v, self.sc, self.seq, self.boot_id, q=int(err))
        self.seq += 1
        return msg

    def send(self, msg):
        self.cli.publish(T_READING.format(sid=self.sid), msg, qos=1)


def parse_spans(items, n):
    out = []
    for it in items or []:
        p = [int(x) for x in it.split(":")]
        out.append(p + [None] * (n - len(p)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--speed", type=float, default=60, help="simulated minutes per real second")
    ap.add_argument("--commission-days", type=float, default=2)
    ap.add_argument("--days", type=float, default=None, help="stop after this many days (default: all 20)")
    ap.add_argument("--no-auto", action="store_true", help="only manual attacks")
    ap.add_argument("--skip", default="", help="comma list of node ids NOT simulated (real hardware)")
    ap.add_argument("--drop", type=float, default=0.0)
    ap.add_argument("--dup", type=float, default=0.0)
    ap.add_argument("--reorder", type=float, default=0.0)
    ap.add_argument("--sensor-error", type=float, default=0.0)
    ap.add_argument("--reboot", action="append", help="sid:minute")
    ap.add_argument("--offline", action="append", help="sid:from:to")
    ap.add_argument("--t-offset", default="0", help="integer, or 'now' for real epoch minutes")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    frng = random.Random(args.seed + 1)              # fault injection randomness
    clean = pe.simulate(rng)
    N = clean.shape[1] if args.days is None else min(clean.shape[1], int(args.days * FS))
    C = int(args.commission_days * FS)
    X = clean.copy()
    lab = np.zeros_like(clean, dtype=int)
    if not args.no_auto:
        for s in range(N_SENS):
            xa, la = pe.inject(clean[s], rng)
            X[s, C:], lab[s, C:] = xa[C:], la[C:]
    off = int(time.time() // 60) // STRIDE * STRIDE if args.t_offset == "now" else int(args.t_offset)
    skip = {int(x) for x in args.skip.split(",") if x.strip()}
    sim_ids = [s for s in range(N_SENS) if s not in skip]
    reboots = {(s, t) for s, t in parse_spans(args.reboot, 2)}
    offline = parse_spans(args.offline, 3)

    tree = load_json("device_tree.json")
    nodes = {s: Node(s, tree) for s in sim_ids}
    lock = threading.Lock()
    state = {"t": 0}

    def on_cmd(cli, ud, m):
        """Manual attack: {"sensor":2,"type":"spoof","minutes":180,"magnitude":1.5}"""
        try:
            c = json.loads(m.payload)
            s, k = int(c["sensor"]), CLASSES.index(c["type"])
            L = int(c.get("minutes", 180)); mag = float(c.get("magnitude", 1.5))
        except Exception as e:
            print("bad attack cmd", e); return
        if s not in nodes:
            return                       # a real node handles its own lab attacks
        with lock:
            t1 = state["t"] + 1; t2 = min(t1 + L, N)
            x = clean[s]
            if k == 1:
                X[s, t1:t2] = X[s, t1 - 1]
            elif k == 2:
                d = int(c.get("delay", 600)); X[s, t1:t2] = x[t1 - d:t2 - d]
            elif k == 3:
                X[s, t1:t2] = x[t1:t2] + mag
            elif k == 4:
                X[s, t1:t2] = x[t1:t2] + mag * np.arange(t2 - t1) / (t2 - t1)
            else:
                X[s, t1:t2] = x[t1:t2]
            lab[s, t1:t2] = k
        print(f"[attacker] {CLASSES[k]} on sensor {s} for {L} min from t={t1 + off}")

    ctl = mqtt_client("lab-attacker")
    ctl.on_message = on_cmd
    ctl.subscribe(T_ATTACK_CMD)
    ctl.loop_start()

    print(f"fleet: nodes {sim_ids} (skipped {sorted(skip) or 'none'}), {N} min, speed x{args.speed:g}, "
          f"commissioning first {C} min clean, t offset {off}")
    held = []                                        # (release_step, sid, msg) for reordering
    faults = dict(dropped=0, duplicated=0, reordered=0, sensor_errors=0)
    dt = 1.0 / args.speed
    nxt = time.perf_counter()
    for t in range(N):
        with lock:
            state["t"] = t
            vals = X[:, t].copy()
        for s in sim_ids:
            node = nodes[s]
            if (s, t) in reboots:
                node.boot(); print(f"[fleet] node {s} rebooted at t={t}")
            if any(o[0] == s and o[1] <= t < o[2] for o in offline):
                continue
            err = frng.random() < args.sensor_error
            msg = node.reading(t + off, vals[s], err)
            faults["sensor_errors"] += err
            if frng.random() < args.drop:
                faults["dropped"] += 1; continue
            if frng.random() < args.reorder:
                held.append((t + frng.randint(1, 5), s, msg)); faults["reordered"] += 1; continue
            node.send(msg)
            if frng.random() < args.dup:
                node.send(msg); faults["duplicated"] += 1
        for item in [h for h in held if h[0] <= t]:
            nodes[item[1]].send(item[2]); held.remove(item)
        if (t + 1) % STRIDE == 0:
            with lock:
                for s in sim_ids:
                    ctl.publish(T_GT, json.dumps({"sid": s, "t0": t + 1 - STRIDE + off,
                                                  "labels": lab[s, t + 1 - STRIDE:t + 1].tolist()},
                                                 separators=(",", ":")), qos=1)
        if t % FS == 0:
            print(f"[fleet] day {t // FS}  t={t + off}")
        nxt += dt
        time.sleep(max(0.0, nxt - time.perf_counter()))
    print(f"fleet finished; injected faults: {faults}")
    time.sleep(2)


if __name__ == "__main__":
    main()
