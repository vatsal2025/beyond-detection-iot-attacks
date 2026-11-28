"""Generates docs/wiring_diagram.svg (breadboard-style wiring for the 3 nodes).

    python docs/make_wiring_svg.py
Edit pin choices here, not in the SVG. Must match firmware/esp32_node/config.h and firmware/arduino_pir/arduino_pir.ino.
"""
import os

W, H = 1400, 920
C = dict(v33="#d62828", v5="#f08c00", gnd="#1b1b1b", data="#2b9348", scl="#7b2cbf", sda="#c99700",
         pir="#0096c7", usb="#7d8597", wifi="#3a86ff", ink="#23262b", mute="#5c6470")
FONT = "font-family=\"Inter, 'Segoe UI', Arial, sans-serif\""
out = []
add = out.append


def text(x, y, s, size=12, fill=C["ink"], anchor="middle", weight="normal", extra=""):
    add(f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{weight}" {FONT} {extra}>{s}</text>')


def wire(pts, color, label=None, lpos=None, width=4):
    p = " ".join(f"{x},{y}" for x, y in pts)
    add(f'<polyline points="{p}" fill="none" stroke="#00000033" stroke-width="{width + 2}" stroke-linejoin="round" stroke-linecap="round"/>')
    add(f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>')
    for x, y in (pts[0], pts[-1]):
        add(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{color}" stroke="#fff" stroke-width="1.5"/>')
    if label:
        x, y = lpos
        w = 7 * len(label) + 12
        add(f'<rect x="{x - w / 2}" y="{y - 11}" width="{w}" height="17" rx="4" fill="#ffffff" stroke="{color}" stroke-width="1.5"/>')
        text(x, y + 2, label, 11, color, weight="600")


def breadboard(x, y, w, h=150):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="#f8f7f3" stroke="#cbc6bb" stroke-width="1.5"/>')
    add(f'<line x1="{x + 10}" y1="{y + 8}" x2="{x + w - 10}" y2="{y + 8}" stroke="{C["v33"]}" stroke-width="2"/>')
    add(f'<line x1="{x + 10}" y1="{y + 42}" x2="{x + w - 10}" y2="{y + 42}" stroke="#1f6feb" stroke-width="2"/>')
    add(f'<rect x="{x + 10}" y="{y + 13}" width="{w - 20}" height="10" fill="url(#holes)"/>')
    add(f'<rect x="{x + 10}" y="{y + 27}" width="{w - 20}" height="10" fill="url(#holes)"/>')
    text(x + 6, y + 22, "+", 13, C["v33"], "start", "700")
    text(x + 6, y + 38, "−", 15, "#1f6feb", "start", "700")
    add(f'<rect x="{x + 10}" y="{y + 55}" width="{w - 20}" height="36" fill="url(#holes)"/>')
    add(f'<rect x="{x + 10}" y="{y + 94}" width="{w - 20}" height="6" fill="#e6e2d8"/>')
    add(f'<rect x="{x + 10}" y="{y + 103}" width="{w - 20}" height="36" fill="url(#holes)"/>')
    return y + 18, y + 32       # y of + rail row, y of - rail row


def dht11(x, y, name):
    """3-pin DHT11 module; pins at bottom (VCC, DATA, GND) -> returns pin x list and pin y."""
    add(f'<rect x="{x}" y="{y}" width="76" height="104" rx="5" fill="#1d4e89" stroke="#0f2f57" stroke-width="1.5"/>')
    add(f'<rect x="{x + 12}" y="{y + 8}" width="52" height="62" rx="4" fill="#5aa9e6" stroke="#2f7fc1" stroke-width="1.5"/>')
    for i in range(5):
        add(f'<rect x="{x + 18}" y="{y + 14 + i * 11}" width="40" height="5" rx="1" fill="#3d8fd1"/>')
    text(x + 38, y + 86, name, 11, "#ffffff", weight="600")
    px = [x + 18, x + 38, x + 58]
    for p in px:
        add(f'<rect x="{p - 3}" y="{y + 104}" width="6" height="14" fill="#c9a227"/>')
    for p, lab in zip(px, ("VCC", "DATA", "GND")):
        text(p, y + 99, lab, 8, "#dbe8f5", weight="600")
    return px, y + 118


def oled(x, y):
    add(f'<rect x="{x}" y="{y}" width="150" height="104" rx="5" fill="#173a6a" stroke="#0d2442" stroke-width="1.5"/>')
    add(f'<rect x="{x + 12}" y="{y + 10}" width="126" height="64" rx="2" fill="#050608"/>')
    add(f'<text x="{x + 22}" y="{y + 32}" font-size="12" fill="#7fdbff" font-family="Consolas, monospace">A 23.0C 41%</text>')
    add(f'<text x="{x + 22}" y="{y + 50}" font-size="11" fill="#7fdbff" font-family="Consolas, monospace">MQTT ok  sc:0</text>')
    add(f'<text x="{x + 22}" y="{y + 66}" font-size="11" fill="#7fdbff" font-family="Consolas, monospace">WiFi -58dBm</text>')
    text(x + 75, y + 88, "OLED SSD1306 (I²C)", 10, "#dbe8f5", weight="600")
    px = [x + 30, x + 60, x + 90, x + 120]
    for p, lab in zip(px, ("GND", "VCC", "SCL", "SDA")):
        add(f'<rect x="{p - 3}" y="{y + 104}" width="6" height="14" fill="#c9a227"/>')
        text(p, y + 99, lab, 8, "#dbe8f5", weight="600")
    return dict(zip(("GND", "VCC", "SCL", "SDA"), px)), y + 118


def header(x0, y, step, labels, used, below=True):
    pos = {}
    for i, lab in enumerate(labels):
        x = x0 + i * step
        pos[lab] = x
        pos[f"{lab}#{i}"] = x
        if lab == "…":
            text(x, y + 4, "…", 12, "#c7cbd1")
            continue
        ring = used.get(f"{lab}#{i}") or used.get(lab)
        add(f'<rect x="{x - 5}" y="{y - 5}" width="10" height="10" rx="1.5" fill="#2b2b2b" stroke="{ring or "#8d8d8d"}" stroke-width="{2.5 if ring else 1}"/>')
        add(f'<circle cx="{x}" cy="{y}" r="2" fill="#d8d8d8"/>')
        ty = y + 17 if below else y - 9
        text(x, ty, lab, 8.5, "#ffffff" if ring else "#c7cbd1", weight="700" if ring else "normal")
    return pos


# ------------------------------------------------------------------ canvas
add(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
    f'aria-label="Wiring: NodeMCU ESP8266 with DHT11 on D5 and OLED on D1/D2; ESP32-PICO-KIT with DHT11 on IO4; '
    f'Arduino with PIR on D2; both Wi-Fi boards powered by laptop 2 and send MQTT over Wi-Fi to laptop 1, the gateway; Arduino on laptop 1 over USB">')
add('<defs><pattern id="holes" width="10" height="10" patternUnits="userSpaceOnUse">'
    '<rect x="3.5" y="3.5" width="3.2" height="3.2" rx="0.6" fill="#b9b3a6"/></pattern>'
    f'<marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{C["wifi"]}"/></marker>'
    f'<marker id="arrg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
    f'<path d="M0,0 L10,5 L0,10 z" fill="{C["usb"]}"/></marker></defs>')
add(f'<rect x="0" y="0" width="{W}" height="{H}" rx="10" fill="#ecebe6"/>')
for x in (628, 1042):
    add(f'<line x1="{x}" y1="20" x2="{x}" y2="680" stroke="#c9c5bb" stroke-width="1.5" stroke-dasharray="6 6"/>')

# ------------------------------------------------------------------ NODE A: NodeMCU v3 (ESP8266, ESP-12E) + DHT11 + OLED
text(40, 36, "NODE A · NodeMCU v3 (ESP8266 · ESP-12E)", 16, C["ink"], "start", "700")
text(40, 56, "publishes stream 0 (temperature A) + stream 2 (humidity A) · shows status on OLED", 11.5, C["mute"], "start")
opins, opy = oled(80, 72)
dpx, dpy = dht11(330, 72, "DHT11 #1")
rp, rm = breadboard(55, 230, 540)
# NodeMCU drawn rotated 90 deg clockwise from the photo: USB on the right, the photo's left header on top
bx, by, bw, bh = 85, 470, 470, 150
add(f'<rect x="{bx}" y="{by}" width="{bw}" height="{bh}" rx="6" fill="#1e2024" stroke="#0b0c0e" stroke-width="2"/>')
add(f'<rect x="{bx + 8}" y="{by + 40}" width="70" height="70" rx="2" fill="#c8a14a" opacity="0.35"/>')
add(f'<rect x="{bx + 50}" y="{by + 38}" width="120" height="74" rx="3" fill="#b9bec6" stroke="#8a9099"/>')
text(bx + 110, by + 70, "ESP-12E", 11, "#2a2d33", weight="700")
text(bx + 110, by + 86, "ESP8266MOD", 9, "#2a2d33")
text(bx + 30, by + 80, "antenna", 9, "#c7cbd1", extra=f'transform="rotate(-90 {bx + 30} {by + 76})"')
add(f'<rect x="{bx + bw - 6}" y="{by + 58}" width="26" height="34" rx="3" fill="#c9ced6" stroke="#8a9099"/>')
text(bx + bw - 34, by + 79, "USB", 10, "#c7cbd1", weight="700")
text(bx + 300, by + 72, "NodeMCU v3 (ESP8266)", 13, "#ffffff", weight="700")
text(bx + 300, by + 90, "labels as printed: 3V = 3.3 V, G = GND", 9.5, "#c7cbd1")
top = ["D0", "D1", "D2", "D3", "D4", "3V", "G", "D5", "D6", "D7", "D8", "RX", "TX", "G", "3V"]
bot = ["A0", "G", "VU", "S3", "S2", "S1", "SC", "SO", "SK", "G", "3V", "EN", "RST", "G", "VIN"]
used = {"D1": C["scl"], "D2": C["sda"], "D5": C["data"], "G#13": C["gnd"], "3V#14": C["v33"]}
tp = header(bx + 30, by + 14, 29, top, used, below=True)
header(bx + 30, by + bh - 14, 29, bot, {}, below=False)
# wires node A
wire([(opins["VCC"], opy), (opins["VCC"], rp)], C["v33"])
wire([(opins["GND"], opy), (opins["GND"], rm)], C["gnd"])
wire([(dpx[0], dpy), (dpx[0], rp)], C["v33"])
wire([(dpx[2], dpy), (dpx[2], rm)], C["gnd"])
wire([(tp["3V#14"], by + 14), (tp["3V#14"], rp)], C["v33"], "3V", (tp["3V#14"] - 2, 410))
wire([(tp["G#13"], by + 14), (tp["G#13"], rm)], C["gnd"], "G", (tp["G#13"] - 20, 445))
wire([(opins["SCL"], opy), (opins["SCL"], 405), (tp["D1"], 405), (tp["D1"], by + 14)], C["scl"], "SCL → D1", (104, 392))
wire([(opins["SDA"], opy), (opins["SDA"], 425), (tp["D2"], 425), (tp["D2"], by + 14)], C["sda"], "SDA → D2", (248, 425))
wire([(dpx[1], dpy), (dpx[1], 445), (tp["D5"], 445), (tp["D5"], by + 14)], C["data"], "DATA → D5", (398, 445))

# ------------------------------------------------------------------ NODE B: ESP32-PICO-KIT + DHT11
text(655, 36, "NODE B · ESP32-PICO-KIT", 16, C["ink"], "start", "700")
text(655, 56, "publishes stream 1 (temperature B) + stream 3 (humidity B)", 11.5, C["mute"], "start")
d2x, d2y = dht11(700, 72, "DHT11 #2")
text(840, 250, "no breadboard: female-to-female", 11, C["mute"], "start", "600")
text(840, 266, "jumpers, module straight to board", 11, C["mute"], "start")
px0, py0, pw, ph = 690, 470, 320, 120
add(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" rx="6" fill="#1e2024" stroke="#0b0c0e" stroke-width="2"/>')
add(f'<rect x="{px0 + 20}" y="{py0 + 38}" width="44" height="44" rx="3" fill="#3a3d44" stroke="#8a9099"/>')
text(px0 + 42, py0 + 64, "PICO-D4", 8.5, "#e5e7eb", weight="700")
add(f'<rect x="{px0 + pw - 6}" y="{py0 + 44}" width="24" height="32" rx="3" fill="#c9ced6" stroke="#8a9099"/>')
text(px0 + 175, py0 + 66, "ESP32-PICO-KIT", 13, "#ffffff", weight="700")
text(px0 + 175, py0 + 82, "header J3 (find pins by label)", 9.5, "#c7cbd1")
j3 = ["…", "IO14", "IO12", "IO13", "IO15", "IO2", "IO4", "IO0", "3V3", "GND", "5V"]
pp = header(px0 + 22, py0 + 14, 28, j3, {"IO4": C["data"], "3V3": C["v33"], "GND": C["gnd"]})
wire([(d2x[2], d2y), (d2x[2], 330), (pp["GND"], 330), (pp["GND"], py0 + 14)], C["gnd"], "GND → GND", (900, 330))
wire([(d2x[0], d2y), (d2x[0], 375), (pp["3V3"], 375), (pp["3V3"], py0 + 14)], C["v33"], "VCC → 3V3", (860, 375))
wire([(d2x[1], d2y), (d2x[1], 425), (pp["IO4"], 425), (pp["IO4"], py0 + 14)], C["data"], "DATA → IO4", (800, 425))

# ------------------------------------------------------------------ NODE C: Arduino + PIR
text(1062, 36, "NODE C · Arduino + PIR", 16, C["ink"], "start", "700")
text(1062, 56, "occupancy (motion) → USB serial → gateway", 11.5, C["mute"], "start")
qx, qy = 1150, 80
add(f'<rect x="{qx}" y="{qy}" width="140" height="104" rx="5" fill="#2d6a4f" stroke="#1b4332" stroke-width="1.5"/>')
add(f'<circle cx="{qx + 70}" cy="{qy + 46}" r="38" fill="#f4f4f0" stroke="#cfcfc8" stroke-width="2"/>')
for r in (26, 14):
    add(f'<circle cx="{qx + 70}" cy="{qy + 46}" r="{r}" fill="none" stroke="#dcdcd4" stroke-width="1.5"/>')
text(qx + 70, qy + 50, "PIR", 11, "#555", weight="700")
for i, cx in enumerate((qx + 14, qx + 126)):
    add(f'<circle cx="{cx}" cy="{qy + 20}" r="7" fill="#f08c00" stroke="#9c5a00"/>')
text(qx + 70, qy - 6, "HC-SR501 (dome lifts off; labels under it)", 9.5, C["mute"], weight="600")
qp = {"VCC": qx + 40, "OUT": qx + 70, "GND": qx + 100}
for lab, x in qp.items():
    add(f'<rect x="{x - 3}" y="{qy + 104}" width="6" height="14" fill="#c9a227"/>')
    text(x, qy + 99, lab, 8.5, "#d8f3dc", weight="700")
ux, uy, uw, uh = 1085, 440, 270, 190
add(f'<rect x="{ux}" y="{uy}" width="{uw}" height="{uh}" rx="8" fill="#00878f" stroke="#005f66" stroke-width="2"/>')
add(f'<rect x="{ux - 14}" y="{uy + 28}" width="40" height="40" rx="3" fill="#c9ced6" stroke="#8a9099"/>')
text(ux + 6, uy + 53, "USB", 9, "#2a2d33", weight="700")
add(f'<rect x="{ux - 10}" y="{uy + 130}" width="34" height="36" rx="3" fill="#2b2b2b"/>')
add(f'<rect x="{ux + 120}" y="{uy + 92}" width="120" height="30" rx="3" fill="#1e2024"/>')
text(ux + 180, uy + 112, "ATmega328P", 10, "#e5e7eb", weight="700")
text(ux + 150, uy + 78, "ARDUINO UNO", 13, "#ffffff", weight="700")
dig = ["8", "7", "6", "5", "4", "3", "2", "1", "0"]
dp = header(ux + 100, uy + 14, 19, dig, {"2": C["pir"]})
pwr = ["IOREF", "RST", "3V3", "5V", "GND", "GND", "VIN"]
pw_ = header(ux + 60, uy + uh - 14, 26, pwr, {"5V": C["v5"], "GND": C["gnd"]}, below=False)
text(dp["4"], uy + 46, "digital pins", 9, "#bfe9ec")
wire([(qp["OUT"], qy + 118), (qp["OUT"], 300), (dp["2"], 300), (dp["2"], uy + 14)], C["pir"], "OUT → D2", (qp["OUT"] + 62, 300))
wire([(qp["VCC"], qy + 118), (qp["VCC"], 250), (1062, 250), (1062, 660), (pw_["5V"], 660), (pw_["5V"], uy + uh - 14)],
     C["v5"], "VCC → 5V", (1120, 660))
wire([(qp["GND"], qy + 118), (qp["GND"], 270), (1378, 270), (1378, 660), (pw_["GND"] + 26 * 0, 660)], C["gnd"])
wire([(pw_["GND"], 660), (pw_["GND"], uy + uh - 14)], C["gnd"], "GND", (1300, 660))

# ------------------------------------------------------------------ two laptops + links
def laptop(x, y, w, title, l1, l2, screen="#0f1420"):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="98" rx="8" fill="#2a2f3a" stroke="#151820" stroke-width="2"/>')
    add(f'<rect x="{x + 10}" y="{y + 10}" width="{w - 20}" height="78" rx="4" fill="{screen}"/>')
    add(f'<rect x="{x - 20}" y="{y + 98}" width="{w + 40}" height="12" rx="5" fill="#9aa1ad"/>')
    text(x + w / 2, y + 36, title, 13.5, "#ffffff", weight="700")
    text(x + w / 2, y + 56, l1, 10.5, "#c7d2fe")
    text(x + w / 2, y + 73, l2, 10.5, "#c7d2fe")


p2x, p2y, p2w = 330, 760, 300        # partner's laptop: USB power for both Wi-Fi boards
g1x, g1y, g1w = 820, 760, 340        # your laptop: gateway
laptop(p2x, p2y, p2w, "LAPTOP 2 (partner) = POWER", "USB power for NodeMCU + PICO-KIT", "+ flashing and serial monitor", "#1a1f14")
laptop(g1x, g1y, g1w, "LAPTOP 1 (you) = EDGE GATEWAY", "MQTT broker · classifier · serial bridge", "cloud dashboard http://127.0.0.1:5000")
# USB power cables to laptop 2
add(f'<path d="M {bx + bw + 20} {by + 75} L 595 {by + 75} L 595 700 L {p2x + 90} 700 L {p2x + 90} {p2y - 4}" fill="none" '
    f'stroke="{C["usb"]}" stroke-width="5" stroke-linejoin="round" marker-end="url(#arrg)"/>')
add(f'<path d="M {px0 + pw + 18} {py0 + 60} L 1030 {py0 + 60} L 1030 725 L {p2x + 210} 725 L {p2x + 210} {p2y - 4}" fill="none" '
    f'stroke="{C["usb"]}" stroke-width="5" stroke-linejoin="round" marker-end="url(#arrg)"/>')
text(p2x + 150, 750, "USB power", 10.5, C["mute"], weight="700")
# Wi-Fi to laptop 1
add(f'<path d="M {bx + 240} {by + bh} C {bx + 240} 745, 760 650, {g1x + 60} {g1y}" fill="none" stroke="{C["wifi"]}" '
    f'stroke-width="2.5" stroke-dasharray="7 6" marker-end="url(#arr)"/>')
text(250, 690, "Wi-Fi · MQTT (streams 0, 2)", 11.5, C["wifi"], weight="700")
add(f'<path d="M {px0 + 160} {py0 + ph} C {px0 + 160} 690, {g1x + 150} 680, {g1x + 150} {g1y}" fill="none" stroke="{C["wifi"]}" '
    f'stroke-width="2.5" stroke-dasharray="7 6" marker-end="url(#arr)"/>')
text(680, 640, "Wi-Fi · MQTT (streams 1, 3)", 11.5, C["wifi"], "start", weight="700")
# Arduino USB to laptop 1
add(f'<path d="M {ux - 14} {uy + 48} L 1048 {uy + 48} L 1048 700 L {g1x + 280} 700 L {g1x + 280} {g1y - 4}" fill="none" '
    f'stroke="{C["usb"]}" stroke-width="5" stroke-linejoin="round" marker-end="url(#arrg)"/>')
text(g1x + 290, 724, "USB: serial data + power", 10.5, C["mute"], "start", "700")
text(g1x + g1w / 2, g1y + 136, "both laptops on the same 2.4 GHz Wi-Fi / phone hotspot", 11, C["ink"], weight="600")

# ------------------------------------------------------------------ legend
lgx, lgy = 30, 745
text(lgx, lgy, "WIRE COLOURS", 11, C["mute"], "start", "700", 'letter-spacing="1.2"')
items = [("v33", "3.3 V"), ("v5", "5 V"), ("gnd", "GND"), ("data", "DHT11 data"), ("scl", "I²C SCL"),
         ("sda", "I²C SDA"), ("pir", "PIR signal"), ("usb", "USB cable")]
for i, (k, lab) in enumerate(items):
    x = lgx + (i % 2) * 130
    y = lgy + 22 + (i // 2) * 22
    add(f'<line x1="{x}" y1="{y - 4}" x2="{x + 30}" y2="{y - 4}" stroke="{C[k]}" stroke-width="5" stroke-linecap="round"/>')
    text(x + 40, y, lab, 11.5, C["ink"], "start")
text(lgx, lgy + 118, "No resistors needed.", 11, C["ink"], "start", "600")
text(lgx, lgy + 136, "Match the printed pin labels.", 11, C["ink"], "start")
add("</svg>")

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiring_diagram.svg")
with open(path, "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("wrote", path)
