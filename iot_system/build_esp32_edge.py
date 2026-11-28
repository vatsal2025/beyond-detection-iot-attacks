"""Compile firmware/esp32_edge for the ESP32-PICO-KIT with arduino-cli and record flash / RAM use.

    python build_esp32_edge.py   -> artifacts/esp32_build_final.json
"""
import json, os, re, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CLI = os.path.expanduser(r"~\.arduino-cli\arduino-cli.exe")
FQBN = "esp32:esp32:pico32:PartitionScheme=huge_app"
SKETCH = os.path.join(HERE, "firmware", "esp32_edge")
OUT = os.path.join(HERE, "firmware", "build", "esp32_edge")


def main():
    r = subprocess.run([CLI, "compile", "--fqbn", FQBN, "--output-dir", OUT, SKETCH], capture_output=True, text=True)
    log = r.stdout + r.stderr
    if r.returncode:
        print(log[-3000:]); raise SystemExit("build failed")
    fl = re.search(r"Sketch uses (\d+) bytes \((\d+)%\) of program storage space. Maximum is (\d+) bytes", log)
    ram = re.search(r"Global variables use (\d+) bytes \((\d+)%\) of dynamic memory, leaving (\d+) bytes", log)
    res = dict(fqbn=FQBN, flash_bytes=int(fl[1]), flash_pct=int(fl[2]), flash_max=int(fl[3]), ram_bytes=int(ram[1]),
               ram_pct=int(ram[2]), ram_free_bytes=int(ram[3]),
               note="static use reported by arduino-cli; Wi-Fi and MQTT allocate their buffers from the free RAM at run time")
    json.dump(res, open(os.path.join(HERE, "artifacts", "esp32_build_final.json"), "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main()
