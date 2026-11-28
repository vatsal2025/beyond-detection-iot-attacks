# -*- coding: utf-8 -*-
"""Figures for the paper: method pipeline, architecture, comparison chart. Others are copied from report/figs."""
import json, os, shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
ROOT = os.path.join(HERE, "..", "iot_system")
os.makedirs(FIGS, exist_ok=True)
NAVY, GOLD, TXT, GREY = "#1B2A3D", "#B07A2E", "#2F343B", "#8A8F98"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8})
B = json.load(open(os.path.join(ROOT, "eval", "results", "baselines.json")))
EQ = json.load(open(os.path.join(ROOT, "artifacts", "edge_c_equivalence_final.json")))
BUILD = json.load(open(os.path.join(ROOT, "artifacts", "esp32_build_final.json")))
META = json.load(open(os.path.join(ROOT, "artifacts", "edge_model_meta_final.json")))


def box(ax, x, y, w, h, title, lines, fc="white", ec=NAVY, tc=NAVY, lc=TXT, tag=None, fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.12", fc=fc, ec=ec, lw=1.0))
    yy = y + h - 0.16
    if tag:
        ax.text(x + 0.14, yy, tag, color=GOLD, fontsize=6.6, fontweight="bold", va="top"); yy -= 0.27
    ax.text(x + 0.14, yy, title, color=tc, fontsize=fs + 0.6, fontweight="bold", va="top"); yy -= 0.3
    for l in lines:
        ax.text(x + 0.14, yy, l, color=lc, fontsize=fs, va="top"); yy -= 0.26


def arrow(ax, x1, y1, x2, y2, label="", dx=0.08, color=GOLD):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3))
    if label:
        ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2, label, color=TXT, fontsize=6.6, va="center")


def method():
    fig, ax = plt.subplots(figsize=(3.45, 4.5), dpi=300)
    ax.set_xlim(0, 6); ax.set_ylim(0, 8.0); ax.axis("off")
    box(ax, 0.1, 6.55, 5.8, 1.35, "Commissioning (once, clean room)",
        ["joint room model + noise levels per stream", "mean / spread, own-past ridge forecaster (5 lags)"],
        fc="#FBF6EC", tag="ON SITE, 2 DAYS")
    arrow(ax, 3.0, 6.5, 3.0, 6.1)
    box(ax, 0.1, 4.95, 5.8, 1.1, "Window of 60 readings, every 30 readings",
        ["4 streams: T_A, T_B, RH_A, RH_B"])
    arrow(ax, 1.0, 4.9, 1.0, 4.5); arrow(ax, 3.0, 4.9, 3.0, 4.5); arrow(ax, 5.0, 4.9, 5.0, 4.5)
    for i, (t, ls) in enumerate([("Room model", ["residuals,", "isolation", "scores (14)"]),
                                 ("Window stats", ["standardised", "+ same-type", "context (15)"]),
                                 ("Own-past", ["forecaster", "residual", "stats (6)"])]):
        box(ax, 0.1 + i * 1.97, 3.05, 1.86, 1.4, t, ls, fs=6.9)
    arrow(ax, 1.0, 3.0, 2.6, 2.55); arrow(ax, 3.0, 3.0, 3.0, 2.55); arrow(ax, 5.0, 3.0, 3.4, 2.55)
    box(ax, 0.1, 1.55, 5.8, 0.95, "Gate: attack or normal?",
        [f"XGBoost, threshold {META['gate_threshold']:.2f} chosen for <= 2% false alarms"], fc="#EEF2F6")
    arrow(ax, 3.0, 1.5, 3.0, 1.12, "if attack")
    box(ax, 0.1, 0.1, 5.8, 0.97, "Classifier: which attack?", ["stuck, replay, spoof or drift; alert after 2 equal decisions"],
        fc="#EEF2F6")
    plt.savefig(os.path.join(FIGS, "fig_method.png"), bbox_inches="tight", facecolor="white"); plt.close()


def architecture():
    fig, ax = plt.subplots(figsize=(3.45, 3.9), dpi=300)
    ax.set_xlim(0, 6); ax.set_ylim(0, 7.0); ax.axis("off")
    box(ax, 0.1, 5.55, 5.8, 1.35, "Laptop: MQTT broker + dashboard", ["receives alerts and summaries only",
        "trains models, sends signed updates"], fc=NAVY, tc="white", lc="#E7E2D6", tag="CLOUD")
    arrow(ax, 3.0, 4.6, 3.0, 5.5, "Wi-Fi, MQTT: decisions only")
    box(ax, 0.1, 2.6, 5.8, 1.95, "ESP32-PICO-KIT + DHT11 (520 KB SRAM)",
        ["learns the room on site (2 days, stored in flash)",
         "35 features per stream, gate + classifier",
         f"{BUILD['flash_bytes'] / 1024:,.0f} KB flash, {BUILD['ram_free_bytes'] / 1024:.0f} KB RAM left"], tag="EDGE")
    box(ax, 0.1, 0.1, 2.8, 1.75, "NodeMCU ESP8266", ["DHT11: temp + RH", "81-byte stuck check"], tag="NODE A")
    box(ax, 3.1, 0.1, 2.8, 1.75, "Arduino Uno", ["PIR: occupancy", "context for alerts"], tag="NODE C")
    arrow(ax, 1.5, 1.9, 1.5, 2.55, "Wi-Fi, UDP\n1 reading/min")
    arrow(ax, 4.5, 1.9, 4.5, 2.55, "UART via\ndivider")
    plt.savefig(os.path.join(FIGS, "fig_architecture_paper.png"), bbox_inches="tight", facecolor="white"); plt.close()


def comparison():
    conds = [("intel_dht_raw_independent", "Intel,\nunseen rooms"), ("intel_dht_dht11_independent", "Intel, DHT11,\nunseen rooms"),
             ("sim_temp4", "Simulated\nrooms"), ("intel_dht_raw_independent_SAME_ROOMS", "Intel,\nsame rooms")]
    meths = [("ours_all_fa2", "Ours", NAVY), ("seba", "Seba-style [1]", "#6F8FAF"), ("cafd", "CAFD-style [3]", GOLD),
             ("jan", "Jan-style [2]", "#C9CDD3")]
    fig, ax = plt.subplots(figsize=(3.45, 2.2), dpi=300)
    w = 0.2
    for k, (m, lab, c) in enumerate(meths):
        xs, ys = [], []
        for i, (cn, _) in enumerate(conds):
            if m in B[cn]:
                xs.append(i + (k - 1.5) * w); ys.append(B[cn][m]["macro_f1"])
        bars = ax.bar(xs, ys, w * 0.92, color=c, label=lab, edgecolor="none")
        if m == "ours_all_fa2":
            for x, y in zip(xs, ys):
                ax.text(x, y + 0.015, f"{y:.2f}", ha="center", va="bottom", fontsize=5.8, color=NAVY)
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([c for _, c in conds], fontsize=6.6)
    ax.set_ylabel("Naming macro F1", fontsize=7); ax.set_ylim(0, 1.0)
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", labelsize=6.5)
    ax.yaxis.grid(True, color="#E4E6EA", lw=0.5); ax.set_axisbelow(True)
    ax.legend(fontsize=6, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14), handlelength=1.0,
              columnspacing=0.8)
    plt.savefig(os.path.join(FIGS, "fig_comparison.png"), bbox_inches="tight", facecolor="white"); plt.close()


if __name__ == "__main__":
    method(); architecture(); comparison()
    for f in ("fig_resolution.png", "fig_placement.png"):
        shutil.copy(os.path.join(HERE, "..", "report", "figs", f), os.path.join(FIGS, f))
    print("figures ->", FIGS)
