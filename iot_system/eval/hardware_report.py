"""Summarise a hardware run (run_hardware.py) into eval/results/HARDWARE.md and hardware.json.

Reads the edge database (aligned readings, decisions, upstream messages), the cloud database
(ground truth published by the nodes in lab mode) and the Arduino benchmark.
    python eval/hardware_report.py [--period-s 3]
"""
import argparse, json, os, sqlite3, sys
from collections import defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from common import CLASSES, WIN, LIVE, window_truth   # noqa: E402
from sklearn.metrics import f1_score                  # noqa: E402

OUT = os.path.join(HERE, "results")
STREAMS = ["temp A (NodeMCU)", "temp B (PICO-KIT)", "humidity A (NodeMCU)", "humidity B (PICO-KIT)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period-s", type=float, default=3)
    a = ap.parse_args()
    P = a.period_s
    edge = sqlite3.connect(os.path.join(LIVE, "edge.db"))
    cloud = sqlite3.connect(os.path.join(LIVE, "cloud.db"))

    # ---- ground truth from the nodes (lab mode)
    gt = defaultdict(dict)
    for (payload,) in cloud.execute("SELECT payload FROM msgs WHERE topic='lab/groundtruth'"):
        d = json.loads(payload)
        for i, l in enumerate(d["labels"]):
            gt[int(d["sid"])][d["t0"] + i] = l
    dec = edge.execute("SELECT sid, t, pred, p_attack FROM decisions ORDER BY t").fetchall()
    rows = edge.execute("SELECT t, vals, filled FROM readings ORDER BY t").fetchall()
    kv = {k: json.loads(v) for k, v in edge.execute("SELECT k, v FROM kv")}

    # ---- window scoring (same rule as the cloud: majority label of the 60-sample window)
    y, p, clean = [], [], []
    for s, t, pred, _ in dec:
        g = gt.get(s, {})
        lab = np.array([g.get(k, 0) for k in range(t - WIN, t)])
        if pred < 0:
            continue
        y.append(window_truth(lab, "all")); p.append(pred); clean.append(bool((lab == 0).all()))
    y, p, clean = np.array(y), np.array(p), np.array(clean)
    res = {"period_s": P, "windows_scored": int(len(y))}
    if len(y):
        present = sorted(set(y) | set(p))
        res.update(acc=float((y == p).mean()),
                   macro_f1_present_classes=float(f1_score(y, p, average="macro", labels=present, zero_division=0)),
                   det_recall=float(((p > 0) & (y > 0)).sum() / max((y > 0).sum(), 1)),
                   false_alarm_clean=float((p[clean] > 0).mean()) if clean.any() else None,
                   cm=[[int(((y == i) & (p == j)).sum()) for j in range(5)] for i in range(5)])

    # ---- per attack event: detected? correct type? delay
    events = []
    by_sid = defaultdict(list)
    for s, t, pred, pa in dec:
        by_sid[s].append((t, pred, pa))
    for s, g in gt.items():
        ts = sorted(g)
        i = 0
        while i < len(ts):
            if g[ts[i]] > 0:
                k, t_s = g[ts[i]], ts[i]
                j = i
                while j < len(ts) and g[ts[j]] == k:
                    j += 1
                t_e = ts[j - 1]
                hits = [(t, pr) for t, pr, _ in by_sid[s] if t_s < t <= t_e + WIN and pr > 0]
                labs = [pr for _, pr in hits]
                major = max(set(labs), key=labs.count) if labs else None
                events.append(dict(stream=STREAMS[s], attack=CLASSES[k], samples=t_e - t_s + 1,
                                   detected=bool(hits), predicted=sorted({CLASSES[pr] for _, pr in hits}),
                                   majority=CLASSES[major] if major else None, correct_type=major == k,
                                   delay_samples=(hits[0][0] - t_s) if hits else None,
                                   delay_s=round((hits[0][0] - t_s) * P, 1) if hits else None))
                i = j
            else:
                i += 1
    res["events"] = events

    # ---- link / system numbers from the last summary the edge sent
    summ = [json.loads(x) for (x,) in edge.execute("SELECT payload FROM outbox WHERE topic LIKE '%summary' ORDER BY id")]
    last = summ[-1] if summ else {}
    res["link"] = {k: last.get(k) for k in ("msgs_in", "bytes_in", "msgs_out", "bytes_out", "filled", "dup", "late",
                                             "sensor_err", "lost_seq", "reboots", "gaps", "lag_ms_p50", "lag_ms_p95",
                                             "infer_ms_p50", "occupied_last_hour")}
    if last.get("bytes_in"):
        res["link"]["uplink_saving"] = 1 - last["bytes_out"] / last["bytes_in"]
    res["commission_quality"] = kv.get("commission_quality")
    res["readings_aligned"] = len(rows)
    res["readings_complete"] = sum(1 for r in rows if r[2] == 0)
    if rows:
        V = np.array([json.loads(v) for _, v, f in rows if f == 0])
        res["stream_ranges"] = {STREAMS[s]: [float(np.percentile(V[:, s], 1)), float(np.percentile(V[:, s], 99))] for s in range(V.shape[1])}
    b = os.path.join(LIVE, "arduino_bench.json")
    res["arduino_bench"] = json.load(open(b)) if os.path.exists(b) else None
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "hardware.json"), "w"), indent=1)

    # ---- markdown
    L = ["# Hardware run", "", f"Sample period {P:g} s (fast test), window {WIN} samples = {WIN * P / 60:.0f} min. "
         f"{res['readings_aligned']} aligned samples ({res['readings_complete']} with all 4 streams).", ""]
    if "stream_ranges" in res:
        L += ["| Stream | Range (1st–99th percentile) |", "|---|---|"] + [f"| {k} | {v[0]:.1f} – {v[1]:.1f} |" for k, v in res["stream_ranges"].items()] + [""]
    L += ["## Attacks (lab mode, one stream at a time)", "", "| Stream | Attack | Length | Detected | Named as (majority of alarm windows) | Also seen | Delay |", "|---|---|---|---|---|---|---|"]
    for e in events:
        L.append(f"| {e['stream']} | {e['attack']} | {e['samples']} samples | {'yes' if e['detected'] else 'no'} | "
                 f"{e['majority'] or '–'}{' ✓' if e['correct_type'] else ''} | {', '.join(e['predicted']) or '–'} | "
                 f"{e['delay_s'] if e['delay_s'] is not None else '–'} s |")
    if events:
        L.append(f"\n**{sum(e['detected'] for e in events)}/{len(events)} detected, "
                 f"{sum(e['correct_type'] for e in events)}/{len(events)} named correctly.**")
    if len(y):
        L += ["", f"Windows scored: {res['windows_scored']}; accuracy {res['acc']:.3f}; macro F1 (classes present) "
              f"{res['macro_f1_present_classes']:.3f}; detection recall {res['det_recall']:.2f}; "
              f"false alarms on clean windows {res['false_alarm_clean'] if res['false_alarm_clean'] is not None else float('nan'):.3f}."]
    lk = res["link"]
    L += ["", "## System", "",
          f"* Device → edge latency: median {lk.get('lag_ms_p50')} ms, p95 {lk.get('lag_ms_p95')} ms (Wi-Fi + MQTT, NTP clocks)",
          f"* Edge inference: {lk.get('infer_ms_p50')} ms per step for all 4 streams (laptop CPU)",
          f"* Readings in: {lk.get('msgs_in')} ({lk.get('bytes_in')} B); upstream: {lk.get('msgs_out')} msgs ({lk.get('bytes_out')} B)"
          + (f" → {100 * lk['uplink_saving']:.1f}% less WAN traffic than sending raw readings" if lk.get("uplink_saving") else ""),
          f"* Lost (sequence gaps): {lk.get('lost_seq')}, duplicates: {lk.get('dup')}, late: {lk.get('late')}, "
          f"sensor errors: {lk.get('sensor_err')}, filled samples: {lk.get('filled')}, node reboots: {lk.get('reboots')}"]
    # ---- device tier: how the cheap nodes carry the code (compile-time sizes + measured on the running boards)
    def jl(name):
        f = os.path.join(LIVE, name)
        return json.load(open(f)) if os.path.exists(f) else {}
    na, nb, ab, er = jl("device_nodeA.json"), jl("device_nodeB.json"), res["arduino_bench"] or {}, jl("edge_resources.json")
    res["device_tier"] = dict(nodeA=na, nodeB=nb, arduino=ab, edge=er)
    json.dump(res, open(os.path.join(OUT, "hardware.json"), "w"), indent=1)
    L += ["", "## Device tier: the model on cheap nodes", "",
          "| | NodeMCU v3 (ESP8266, node A) | ESP32-PICO-KIT (node B) | Arduino Uno (ATmega328P, node C) |",
          "|---|---|---|---|",
          "| CPU / RAM | 80 MHz, 1 core, 80 KB RAM | 240 MHz, 2 cores, 320 KB RAM | 16 MHz, 2 KB SRAM |",
          "| Job | DHT11 (T + RH), stuck self-check, OLED, Wi-Fi/MQTT, lab attacks | DHT11 (T + RH), stuck self-check, Wi-Fi/MQTT, lab attacks | PIR, stuck self-check benchmark, USB serial |",
          "| Firmware image | 303 KB of 1 MB flash | 997 KB of 1.25 MB app partition | 5.8 KB of 32 KB flash |",
          "| Static RAM | 45.4 KB of 80 KB (56%) | 99.5 KB of 320 KB (30%) | 596 B of 2 KB (29%) |",
          f"| Free heap while running | {na.get('heap_free_min', '–')} B | {nb.get('heap_free_min', '–')} B | {ab.get('free_sram_bytes', '–')} B |",
          f"| Stuck self-check (4 features + 9-node tree, 60 samples) | {', '.join(map(str, na.get('selfcheck_us', []))) or '–'} µs | "
          f"{', '.join(map(str, nb.get('selfcheck_us', []))) or '–'} µs | {ab.get('features_us', 0) / 1000:.2f} ms + {ab.get('tree_us', 0):.1f} µs |",
          f"| Self-check model size | 81 B per stream kind | 81 B per stream kind | 81 B |",
          f"| Sample period (target 3 s) | {na.get('sample_interval_s_mean', 0):.2f} ± {na.get('sample_interval_s_std', 0):.2f} s | "
          f"{nb.get('sample_interval_s_mean', 0):.3f} ± {nb.get('sample_interval_s_std', 0):.3f} s | event-driven |",
          "| Payload per reading | ~85 B JSON (protocol v2) | ~85 B JSON | 1 line / event |", "",
          "## Edge tier (laptop gateway)", ""]
    if er:
        L += [f"* Edge gateway process: {er['edge_gateway']['cpu_pct_one_core']}% of one CPU core, {er['edge_gateway']['rss_mb']} MB RAM "
              f"(XGBoost gate + 4-class classifier, 696 KB model); whole stack incl. broker, dashboard, bridge: {er['total_rss_mb']} MB",
              "* Fits a Raspberry Pi 4 class gateway (1–8 GB RAM) with large margin; the lite model is 159 KB"]
    open(os.path.join(OUT, "HARDWARE.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
