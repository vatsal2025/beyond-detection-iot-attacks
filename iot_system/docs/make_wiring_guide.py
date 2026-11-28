"""Builds docs/wiring_guide.html (diagram + pin tables + build steps). Run make_wiring_svg.py first."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
svg = open(os.path.join(HERE, "wiring_diagram.svg"), encoding="utf-8").read()


def sw(var):
    return f'<span class="sw" style="background:var(--{var})"></span>'


def table(rows):
    body = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{sw(c)}{d}</td></tr>" for a, b, c, d in rows)
    return f"<table><tr><th>From</th><th>To</th><th>Wire</th></tr>{body}</table>"


node_a = table([
    ("DHT11 #1 VCC", "breadboard + rail", "v33", "3.3 V"),
    ("DHT11 #1 GND", "breadboard − rail", "gnd", "GND"),
    ("DHT11 #1 DATA", "<code>D5</code> (GPIO14)", "data", "data"),
    ("OLED VCC", "+ rail", "v33", "3.3 V"),
    ("OLED GND", "− rail", "gnd", "GND"),
    ("OLED SCL", "<code>D1</code> (GPIO5)", "scl", "SCL"),
    ("OLED SDA", "<code>D2</code> (GPIO4)", "sda", "SDA"),
    ("NodeMCU <code>3V</code>", "+ rail", "v33", "3.3 V"),
    ("NodeMCU <code>G</code>", "− rail", "gnd", "GND"),
    ("NodeMCU USB", "laptop 2", "usb", "power")])
node_b = table([
    ("DHT11 #2 VCC", "PICO-KIT <code>3V3</code>", "v33", "3.3 V"),
    ("DHT11 #2 GND", "PICO-KIT <code>GND</code>", "gnd", "GND"),
    ("DHT11 #2 DATA", "PICO-KIT <code>IO4</code>", "data", "data"),
    ("PICO-KIT USB", "laptop 2", "usb", "power")])
node_c = table([
    ("PIR VCC", "Arduino <code>5V</code>", "v5", "5 V"),
    ("PIR OUT", "Arduino <code>D2</code>", "pir", "signal"),
    ("PIR GND", "Arduino <code>GND</code>", "gnd", "GND"),
    ("Arduino USB", "laptop 1", "usb", "data + power")])

CSS = """
/* Layout: bench sheet. One wide figure, then per-node pin tables, then the build sequence */
:root{--bg:#f3f2ee;--panel:#ffffff;--fg:#1f2328;--mute:#5f6670;--line:#dcd9d1;--warn:#b45309;
--sans:"IBM Plex Sans","Segoe UI",Arial,sans-serif;--mono:"IBM Plex Mono",Consolas,monospace;
--v33:#d62828;--v5:#f08c00;--gnd:#444;--data:#2b9348;--scl:#7b2cbf;--sda:#c99700;--pir:#0096c7;--usb:#7d8597}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#15171b;--panel:#1d2026;--fg:#e7e9ec;--mute:#9aa2ad;--line:#2f333b;--warn:#f59e0b;--gnd:#b8bcc4;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#15171b;--panel:#1d2026;--fg:#e7e9ec;--mute:#9aa2ad;--line:#2f333b;--warn:#f59e0b;--gnd:#b8bcc4;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:15px/1.55 var(--sans);padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:28px 48px}
.wrap{max-width:1240px;margin:0 auto;display:grid;gap:28px}
h1{font-size:28px;line-height:1.2;margin:0;text-wrap:balance;letter-spacing:-.01em}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:var(--mute);margin:0 0 12px;font-weight:600}
.lede{color:var(--mute);max-width:68ch;margin:6px 0 0}
figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px}
.scroll{overflow-x:auto}
.scroll svg{display:block;min-width:900px;width:100%;height:auto}
figcaption{color:var(--mute);font-size:13px;margin-top:8px;max-width:90ch}
.nodes{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.node{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;min-width:0}
.node h3{margin:0 0 2px;font-size:17px}.node p{margin:0 0 10px;color:var(--mute);font-size:13px}
.node p.after{margin:10px 0 0}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:6px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:var(--mute);font-weight:600}
code{font-family:var(--mono);font-size:13px}
.sw{display:inline-block;width:22px;height:5px;border-radius:3px;vertical-align:middle;margin-right:6px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}
@media(max-width:820px){.cols{grid-template-columns:1fr}}
ol,ul{margin:0;padding-left:22px;display:grid;gap:8px}
.box{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:18px;min-width:0}
.warn{border-left:4px solid var(--warn)}
.warn strong{color:var(--warn)}
"""

html = f"""<title>Room Sensor Node Wiring</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header>
<h1>Room sensor node wiring</h1>
<p class="lede">Three nodes for the CSD457 attack-classification build. Two Wi-Fi nodes with a DHT11 each give four data streams; an Arduino occupancy node reaches the gateway over USB. One breadboard, two laptops: laptop 2 only powers the NodeMCU and the PICO-KIT, laptop 1 is the gateway.</p>
</header>
<figure>
<div class="scroll">{svg}</div>
<figcaption>Both Wi-Fi boards draw power from laptop 2 but send their data over Wi-Fi (MQTT) to laptop 1, which runs the broker, the classifier and the dashboard. The Arduino has no Wi-Fi, so it plugs into laptop 1 and the gateway reads its PIR state over USB.</figcaption>
</figure>
<section>
<h2>Connections, pin by pin</h2>
<div class="nodes">
<div class="node"><h3>Node A · NodeMCU v3 (ESP8266)</h3><p>Streams 0 (temperature A) and 2 (humidity A)</p>{node_a}
<p class="after">Any <code>3V</code> and <code>G</code> pin works; the board has several. Leave <code>D3</code>, <code>D4</code> and <code>D8</code> free: the ESP8266 reads them at power-up to decide how to start.</p></div>
<div class="node"><h3>Node B · ESP32-PICO-KIT</h3><p>Streams 1 (temperature B) and 3 (humidity B)</p>{node_b}
<p class="after">Leave <code>IO6</code> to <code>IO11</code>, <code>IO16</code> and <code>IO17</code> free on the PICO-KIT: the built-in flash uses them.</p></div>
<div class="node"><h3>Node C · Arduino + PIR</h3><p>Occupancy, read by the laptop over USB</p>{node_c}
<p class="after">An Uno needs a USB-B (printer-style) cable, not micro-USB. A Nano uses the same pin names.</p></div>
</div>
</section>
<div class="cols">
<section class="box">
<h2>Build sequence</h2>
<ol>
<li>Keep every USB cable unplugged while wiring.</li>
<li>Node A: run the NodeMCU's <code>3V</code> and <code>G</code> pins to the breadboard's + and − rails. The NodeMCU v3 is too wide to sit on one breadboard and still leave free holes, so place it beside the breadboard and use male-to-female jumpers.</li>
<li>Plug the DHT11 and OLED power pins into the rails, then run their signal wires straight to the NodeMCU pins in the table.</li>
<li>Node B needs no breadboard: three female-to-female jumpers from the DHT11 module straight to <code>3V3</code>, <code>GND</code> and <code>IO4</code> on the PICO-KIT. If you only have male-to-male jumpers, plug the PICO-KIT into the free half of the breadboard and keep its wires off Node A's rails.</li>
<li>Node C: three jumpers from the PIR to the Arduino. No breadboard needed.</li>
<li>Before plugging in, compare every wire with its table row. The one that matters most: VCC goes to <code>3V</code>/<code>3V3</code> on the Wi-Fi boards and to <code>5V</code> only on the Arduino.</li>
<li>Plug the NodeMCU and the PICO-KIT into laptop 2 and the Arduino into laptop 1, one at a time, and check each power LED.</li>
</ol>
</section>
<section class="box">
<h2>Two-laptop setup</h2>
<ul>
<li><strong>Same network.</strong> Both laptops and both Wi-Fi boards join one 2.4 GHz Wi-Fi network. The ESP8266 and ESP32 cannot see 5 GHz. College Wi-Fi often blocks devices from reaching each other, so a phone hotspot is the safe choice.</li>
<li><strong>Laptop 2 must not sleep.</strong> Keep it on its charger, set "When I close the lid" to "Do nothing" and turn off USB selective suspend. If it sleeps, the boards lose power and the readings stop.</li>
<li><strong>Laptop 1 runs for the whole experiment.</strong> Commissioning needs two days of uninterrupted readings, then the attack runs. Same power settings as laptop 2.</li>
<li><strong>Firewall.</strong> On laptop 1, allow inbound TCP port 1883 (the broker) the first time Windows asks, or the boards cannot connect.</li>
<li><strong>Sensor spacing.</strong> Run the two Wi-Fi boards on opposite sides of laptop 2 so the DHT11s end up about 1 m apart. Keep both clear of the laptop's air vents.</li>
</ul>
</section>
<section class="box warn">
<h2>Check before power-up</h2>
<ul>
<li><strong>Module pin order varies.</strong> DHT11 boards print <code>+ OUT −</code> or <code>VCC DATA GND</code> in different orders; OLEDs come as <code>GND VCC SCL SDA</code> or <code>VCC GND SCL SDA</code>. Follow the printed labels, not the positions in the drawing.</li>
<li><strong>No resistors.</strong> 3-pin DHT11 modules already carry the pull-up. Leave the spare resistors out.</li>
<li><strong>Never put 5 V on a NodeMCU or PICO-KIT pin.</strong> Only the Arduino side uses 5 V. (<code>VU</code>/<code>VIN</code> on the NodeMCU carry 5 V from USB: leave them unconnected.)</li>
<li><strong>Placement:</strong> both DHT11s in the same room, 1 to 2 m apart and at the same height, away from windows, the AC vent and the laptop fan. Keep each DHT11 at least 10 cm from its board, which warms up.</li>
<li><strong>PIR knobs:</strong> time delay fully anticlockwise (about 3 s), sensitivity in the middle, jumper on <code>H</code> (repeat trigger). Allow 60 s to settle after power-up.</li>
</ul>
</section>
</div>
</div>
"""
open(os.path.join(HERE, "wiring_guide.html"), "w", encoding="utf-8").write(html)
print("wrote wiring_guide.html")
