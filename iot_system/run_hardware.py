"""Hardware experiment launcher (laptop 1 = edge gateway). Ctrl+C stops everything.

Starts: MQTT broker (reachable on the Wi-Fi), cloud dashboard, edge gateway (hardware model profile),
the Arduino serial bridge and, unless --no-attacks, the scripted lab attack schedule.

    python run_hardware.py                      # fast test: 3 s samples, 120-sample commissioning
    python run_hardware.py --period-s 60 --commission-samples 1440   # real deployment pace (1 day)
    python run_hardware.py --profile dht11      # if your DHT11 reports whole degrees only
"""
import argparse, os, socket, subprocess, sys, time, webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

ap = argparse.ArgumentParser()
ap.add_argument("--profile", default="dht11_dec", choices=["dht11", "dht11_dec", "room"])
ap.add_argument("--stride", type=int, default=30)
ap.add_argument("--confirm", type=int, default=1)
ap.add_argument("--plan", default="default", choices=["default", "observable"])
ap.add_argument("--replay-delay", type=int, default=150)
ap.add_argument("--period-s", type=float, default=3)
ap.add_argument("--commission-samples", type=int, default=120)
ap.add_argument("--no-attacks", action="store_true")
ap.add_argument("--no-bridge", action="store_true", help="no Arduino connected")
ap.add_argument("--no-browser", action="store_true")
ap.add_argument("--resume", action="store_true", help="keep the learned room model and history (after a Wi-Fi drop)")
ap.add_argument("--from-step", type=int, default=0, help="with --resume: continue the attack schedule here")
ap.add_argument("--bridge-port", default="COM12")
a = ap.parse_args()


def lan_ips():
    out = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            out.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in out if not ip.startswith("127."))


env = dict(os.environ, PYTHONUNBUFFERED="1")
procs = []


def start(*args):
    procs.append(subprocess.Popen([PY, *args], cwd=HERE, env=env))


print(f"Gateway IP addresses on this laptop: {', '.join(lan_ips())}  -> MQTT_HOST in firmware config.h")
try:
    start("broker.py"); time.sleep(2)
    fresh = [] if a.resume else ["--fresh"]
    start("cloud_dashboard.py", *fresh); time.sleep(2)
    start("edge_gateway.py", *fresh, "--profile", a.profile, "--commission-samples", str(a.commission_samples),
          "--period-s", str(a.period_s), "--stride", str(a.stride), "--confirm", str(a.confirm))
    if not a.no_bridge:
        start("serial_bridge.py", "--port", a.bridge_port)
    if not a.no_attacks:
        lab = ["lab_schedule.py", "--period-s", str(a.period_s), "--plan", a.plan, "--replay-delay", str(a.replay_delay)]
        if a.resume:   # room already learned: wait one window (60 samples) of clean data, then continue
            lab += ["--no-wait", "--lead", "70", "--from-step", str(a.from_step)]
        start(*lab)
    if not a.no_browser:
        webbrowser.open("http://127.0.0.1:5000")
    print(f"commissioning takes {a.commission_samples * a.period_s / 60:.0f} min once all 4 streams arrive")
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    for p in procs[::-1]:
        p.terminate()
