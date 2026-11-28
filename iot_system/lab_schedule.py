"""LAB: scripted attack schedule for the hardware experiment.

Waits until the edge gateway reports commissioning done, then sends one attack at a time to the
nodes (lab/attacker/cmd). The firmware alters what it REPORTS for that stream and publishes the true
labels on lab/groundtruth, so the cloud scores the edge live. Durations are in samples (slots).

Default schedule (fast test, 3 s slots): ~25 minutes after commissioning.
    python lab_schedule.py --period-s 3
"""
import argparse, json, threading, time

from common import T_ATTACK_CMD, T_STATUS, mqtt_client

# (stream id, attack, samples, magnitude, gap after)  -- magnitudes sized for DHT11 resolution (1 C / 1 %RH)
SCHEDULE = [
    (0, "spoof", 60, 3.0, 60),     # temperature A reads +3 C
    (3, "drift", 90, 10.0, 60),    # humidity B creeps up to +10 %RH
    (1, "stuck", 60, 0.0, 60),     # temperature B freezes
    (2, "replay", 60, 0.0, 60),    # humidity A replays readings from 150 samples ago
    (1, "spoof", 60, -3.0, 60),    # temperature B reads -3 C
]
# Observable plan: each attack type on the stream where it changes the signal (see eval/calibrate_room.py)
OBSERVABLE = [
    (0, "spoof", 60, 3.0, 50),     # temperature A +3 C
    (3, "drift", 90, 10.0, 50),    # humidity B creeps up to +10 %RH
    (0, "stuck", 60, 0.0, 50),     # temperature A (it varies) freezes
    (3, "replay", 60, 0.0, 50),    # humidity B replays readings from 400 samples (20 min) ago
    (1, "spoof", 60, -3.0, 50),    # temperature B -3 C
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period-s", type=float, default=3)
    ap.add_argument("--lead", type=int, default=30, help="normal samples after commissioning before the first attack")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for commissioning")
    ap.add_argument("--from-step", type=int, default=0, help="resume the schedule at this attack (0-based)")
    ap.add_argument("--plan", default="default", choices=["default", "observable"])
    ap.add_argument("--replay-delay", type=int, default=150)
    a = ap.parse_args()
    online = threading.Event()

    def on_msg(c, u, m):
        try:
            d = json.loads(m.payload)
        except ValueError:
            return
        if d.get("status") == "online" and "commissioned" in d.get("msg", ""):
            online.set()

    cli = mqtt_client("lab-schedule")
    cli.on_message = on_msg
    cli.subscribe(T_STATUS, qos=1)
    cli.loop_start()
    if not a.no_wait:
        print("[lab] waiting for the edge to finish commissioning ...")
        online.wait()
    print(f"[lab] room commissioned; first attack in {a.lead} samples")
    time.sleep(a.lead * a.period_s)
    log = []
    plan = OBSERVABLE if a.plan == "observable" else SCHEDULE
    for sid, kind, n, mag, gap in plan[a.from_step:]:
        cmd = {"sensor": sid, "type": kind, "minutes": n, "magnitude": mag, "delay": a.replay_delay}
        cli.publish(T_ATTACK_CMD, json.dumps(cmd), qos=1)
        log.append(dict(cmd, sent=time.time()))
        print(f"[lab] {time.strftime('%H:%M:%S')} {kind} on stream {sid} for {n} samples (mag {mag})")
        time.sleep((n + gap) * a.period_s)
    json.dump(log, open(f"artifacts/live/lab_schedule_log_{a.from_step}.json", "w"), indent=1)
    print("[lab] schedule complete")


if __name__ == "__main__":
    main()
