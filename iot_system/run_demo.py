"""Start broker, cloud, edge and the sensor fleet in one go. Ctrl+C stops everything.

    python run_demo.py                 # default: x60 speed (1 sim day = 24 s)
    python run_demo.py --speed 120 --no-auto
    python run_demo.py --faults        # realistic network: drops, duplicates, reordering, sensor errors, a reboot
    python run_demo.py --skip 2        # node 2 is a real ESP32 (no simulated node 2)
    python run_demo.py --external-broker   # use Mosquitto already running on MQTT_HOST:MQTT_PORT
"""
import argparse, os, subprocess, sys, time, webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--speed", type=float, default=60)
ap.add_argument("--commission-days", type=float, default=2)
ap.add_argument("--days", type=float, default=None)
ap.add_argument("--no-auto", action="store_true")
ap.add_argument("--lite", action="store_true")
ap.add_argument("--no-browser", action="store_true")
ap.add_argument("--faults", action="store_true", help="inject network / device faults")
ap.add_argument("--skip", default="", help="node ids handled by real hardware")
ap.add_argument("--keep-state", action="store_true", help="do not wipe edge/cloud databases")
ap.add_argument("--external-broker", action="store_true")
ap.add_argument("--exit-when-done", action="store_true", help="stop everything once the fleet finishes")
a = ap.parse_args()

if not os.path.exists(os.path.join(HERE, "artifacts", "edge_gate.ubj")):
    subprocess.check_call([PY, "train_models.py"], cwd=HERE)
from common import ensure_ota_key  # noqa: E402
ensure_ota_key()

env = dict(os.environ, PYTHONUNBUFFERED="1")
procs = []
fresh = [] if a.keep_state else ["--fresh"]


def start(*args):
    procs.append(subprocess.Popen([PY, *args], cwd=HERE, env=env))


try:
    if not a.external_broker:
        start("broker.py"); time.sleep(2)
    start("cloud_dashboard.py", *fresh); time.sleep(2)
    start("edge_gateway.py", "--commission-days", str(a.commission_days), *fresh, *(["--lite"] if a.lite else []))
    time.sleep(2)
    fl = ["sensor_fleet.py", "--speed", str(a.speed), "--commission-days", str(a.commission_days)]
    if a.days:
        fl += ["--days", str(a.days)]
    if a.no_auto:
        fl.append("--no-auto")
    if a.skip:
        fl += ["--skip", a.skip]
    if a.faults:
        fl += ["--drop", "0.02", "--dup", "0.01", "--reorder", "0.02", "--sensor-error", "0.005",
               "--reboot", "1:6000", "--offline", "3:9000:9150"]
    start(*fl)
    if not a.no_browser:
        webbrowser.open("http://127.0.0.1:5000")
    procs[-1].wait()
    if a.exit_when_done:
        time.sleep(12)          # let the cloud write its final live_report.json
        raise KeyboardInterrupt
    print("fleet done; dashboard still up, Ctrl+C to stop")
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    for p in procs[::-1]:
        p.terminate()
