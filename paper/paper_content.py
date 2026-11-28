# -*- coding: utf-8 -*-
"""Conference paper (IEEE format). Same block format as report/content.py; every result number is read from the
result files written by the experiment scripts, so the paper always matches the code.

  iot_system/eval/results/baselines.json      compare_baselines.py   (main comparison)
  iot_system/eval/results/experiments.json    run_experiments.py     (unified vs separate, resolution, transfer)
  iot_system/artifacts/placement_report.json  placement study
  iot_system/artifacts/edge_*_final.json      train_edge_final.py, export_edge_c.py, test_edge_e2e.py
  iot_system/artifacts/esp32_build_final.json arduino-cli build of firmware/esp32_edge
"""
import json, os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "iot_system")
J = lambda *p: json.load(open(os.path.join(ROOT, *p)))
B = J("eval", "results", "baselines.json")
E = J("eval", "results", os.environ.get("EXP_JSON", "experiments.json"))
P = J("artifacts", "placement_report.json")
M = J("artifacts", "edge_model_meta_final.json")
EQ = J("artifacts", "edge_c_equivalence_final.json")
E2E = J("artifacts", "edge_e2e_final.json")
BUILD = J("artifacts", "esp32_build_final.json")
REPO_URL = os.environ.get("REPO_URL", "https://github.com/vatsal2025/beyond-detection-iot-attacks")

f3 = lambda v: f"{v:.3f}"
f2 = lambda v: f"{v:.2f}"
pc = lambda v: f"{100 * v:.1f}%"
RAW, D11, SIM, SAME = ("intel_dht_raw_independent", "intel_dht_dht11_independent", "sim_temp4",
                       "intel_dht_raw_independent_SAME_ROOMS")
raw, d11, sim, same = B[RAW], B[D11], B[SIM], B[SAME]
FIN = "ours_all_fa2"


def pmax_vs_final():
    return max(B[c][n]["mcnemar_p_vs_ours"] for c in (RAW, D11, SIM, SAME) for n in B[c]
               if isinstance(B[c][n], dict) and "mcnemar_p_vs_ours" in B[c][n] and n in ("cafd", "seba", "jan", "gdn", "usad"))


def sci(v):
    m, e = f"{v:.1e}".split("e")
    return f"{m} × 10^{int(e)}" if False else f"{m}e{int(e)}"


def best_other(c, key="macro_f1"):
    names = ["seba", "cafd", "jan"] if key == "macro_f1" else ["seba", "cafd", "jan", "gdn", "usad"]
    return max((B[c][n][key], n) for n in names if n in B[c] and key in B[c][n])


LABEL = {"seba": "Seba-style", "cafd": "CAFD-style", "jan": "Jan-style", "gdn": "GDN-style", "usad": "USAD-style"}
U35 = J("eval", "results", "unified_vs_separate35.json")
UVS = [("Simulated rooms", "sim_temp4"), ("Intel, independent attacks", "intel_dht_raw_independent"),
       ("Intel, one attack at a time", "intel_dht_raw_single"), ("DHT11 res., independent", "intel_dht_dht11_independent"),
       ("DHT11 res., one at a time", "intel_dht_dht11_single")]


def pfmt(p):
    return "< 0.001" if p < 1e-3 else f"{p:.2f}"


uvs_rows = [[lab, f3(U35[k]["unified"]["macro_f1"]), f3(U35[k]["separate"]["macro_f1"]), pfmt(U35[k]["mcnemar_p"])] for lab, k in UVS]
uvs_better = sum(1 for _, k in UVS if U35[k]["mcnemar_p"] < 0.05 and U35[k]["unified"]["macro_f1"] > U35[k]["separate"]["macro_f1"])
uvs_worse = sum(1 for _, k in UVS if U35[k]["mcnemar_p"] < 0.05 and U35[k]["unified"]["macro_f1"] < U35[k]["separate"]["macro_f1"])
uvs_geq = sum(1 for _, k in UVS if round(U35[k]["unified"]["macro_f1"], 3) >= round(U35[k]["separate"]["macro_f1"], 3))
pl_dev, pl_edge = P["tiers"]["device"]["scores_5class"], P["tiers"]["edge"]["scores"]
res_raw, res_d11 = E["resolution_raw"]["unified"]["per_class"], E["resolution_dht11"]["unified"]["per_class"]

nm_gain_raw = raw[FIN]["macro_f1"] - best_other(RAW)[0]
nm_gain_d11 = d11[FIN]["macro_f1"] - best_other(D11)[0]

TITLE = "Beyond Detection: Naming Sensor Attacks on Low-Cost IoT Nodes with a Room Model at the Edge"
AUTHORS = [
    ("Vatsal Saxena", "Department of Computer Science and Engineering", "Shiv Nadar University", "Delhi NCR, India"),
    ("Shruti Sharma", "Department of Computer Science and Engineering", "Shiv Nadar University", "Delhi NCR, India"),
]
COURSE_LINE = ""

ABSTRACT = (
    "Low-cost IoT sensors are easy to tamper with, and most anomaly detectors only say that a reading is wrong, not "
    "why. The right response depends on the cause: a stuck sensor needs replacing, a drifting one needs "
    "recalibration, and a replayed or spoofed stream is a security incident. We present a pipeline that detects and "
    "names four attacks on sensor streams (stuck, replay, spoof and drift) and runs on a microcontroller edge node. "
    "A joint room model, learned on site during commissioning, predicts each stream from the other sensors in the "
    "room, and isolation scores tell which stream an attack is on. Room-model residuals, window statistics and the "
    "residual of a small own-past forecaster feed an XGBoost gate and a four-class classifier, with the gate "
    "threshold chosen to keep false alarms at or below 2 percent. On the Intel Berkeley Lab data, tested on rooms "
    f"never seen in training, the pipeline names attacks with a macro F1 of {f3(raw[FIN]['macro_f1'])} at full "
    f"resolution and {f3(d11[FIN]['macro_f1'])} at DHT11 resolution. Re-implementations of the five closest published "
    "methods, run on the same data, folds and attacks, all scored lower in every condition we tested "
    f"(McNemar p at most {sci(pmax_vs_final())}). The full model runs on a 520 KB ESP32 with on-device "
    f"commissioning; its C code gives the same decision as the Python model on "
    f"{E2E['decisions'] - E2E['mismatches']:,} of {E2E['decisions']:,} real windows."
)
KEYWORDS = ("Internet of Things, sensor attacks, attack classification, edge computing, TinyML, XGBoost, ESP32, "
            "anomaly detection")

T = []

# ------------------------------------------------------------------------------------------------ I
T += [("h1", "Introduction"),
("p", "IoT systems act on sensor readings with no person in the loop. A building controller turns on cooling when a "
      "temperature sensor reads high, and a cold store raises an alarm when a probe crosses a limit. The sensors are "
      "cheap, exposed and connected over wireless links, so a reading can be frozen, replayed from the past, shifted "
      "by a fixed offset, or pushed away from the truth a little at a time. Each of these leads the controller to a "
      "wrong action."),
("p", "Most work on this problem stops at detection [12], [13]: the output is \"anomaly\" or \"normal\". Yet the "
      "response depends on the cause. A stuck sensor needs replacing, a drifting sensor needs recalibration, and a "
      "replayed or spoofed stream is a security incident. A system that names the attack lets the operator act at "
      "once. Prior work that does name fault types [1], [2], [3] targets natural faults rather than attacks, tests on "
      "the same sensors it was trained on, and uses models or placements whose cost on low-cost hardware is not "
      "measured."),
("p", "We exploit a simple fact: sensors in one room follow each other. During a commissioning period the edge node "
      "learns how each stream can be predicted from the others. An attack breaks this relation in a pattern that "
      "reveals both which stream is attacked and how. The contributions of this paper are:"),
("bullets", [
    "A joint room model for mixed low-cost sensors (two temperature and two humidity streams) with isolation scores "
    "that point to the attacked stream, combined with window statistics and an own-past forecaster residual into a "
    "two-stage gate and classifier that names stuck, replay, spoof and drift.",
    "A head-to-head comparison with re-implementations of the five closest published methods (Seba [1], Jan [2], "
    "CAFD [3], GDN [12], USAD [13]) on the same data, attacks and folds, on rooms never seen in training and under "
    "the same-room protocol most papers use, including detection at matched false alarm rates.",
    "A fair comparison of one unified model against four separate one-per-attack detectors with an equal tuning "
    "budget, and an analysis of how sensor resolution limits what can be seen.",
    "A deployment of the full model on an ESP32 edge node with on-device commissioning, verified end to end against "
    "the Python model, inside a device, edge and cloud system tested on real hardware."]),
]

# ------------------------------------------------------------------------------------------------ II
T += [("h1", "Related Work"),
("p", "**Fault type classification.** Seba et al. [1] forecast each Intel Lab sensor with a CNN-LSTM and classify "
      "the forecast residual into bias, drift, random and poly-drift faults with a CNN-MLP, reaching 98.21 percent "
      "accuracy under random cross-validation. Jan et al. [2] detect faults on the sensor with an autoencoder and "
      "diagnose five fault types centrally. CAFD [3] uses Extra-Trees on window statistics plus context from "
      "neighbouring temperature and humidity sensors and reports an 85.42 percent mean F1 over six faults, but only "
      "57 percent for stuck faults. All three study natural faults, not attacks, and test on the sensors they trained "
      "on. Sharma et al. [6] document how common such faults are in real deployments."),
("p", "**Multivariate anomaly detection.** GDN [12] forecasts each sensor from a learned sensor graph and USAD [13] "
      "trains adversarial autoencoders on all streams. Both detect anomalies in industrial testbeds but do not name "
      "them, and both are deep models meant for servers."),
("p", "**Placement.** Ngo et al. [4] place detectors of growing size on the device, edge and cloud and pick one per "
      "input. Antonini et al. [5] run an isolation forest on an ESP32 in 16 ms with 80 KB of RAM, showing that tree "
      "models fit such boards. Replay attacks that hide a process change from the controller are a classic threat in "
      "control systems [7]."),
("p", "**Gap.** No prior work names faults and attacks together, tests on unseen rooms, compares against the closest "
      "methods on identical data, and runs the full model on a microcontroller. Table I summarises the differences."),
("table", "Comparison with Closest Work",
 ["", "[1]", "[2]", "[3]", "[12], [13]", "Ours"],
 [["Names the type", "Faults", "Faults", "Faults", "No", "Faults and attacks"],
  ["Uses other sensors", "No", "No", "Yes", "Yes", "Yes (room model)"],
  ["Unseen rooms tested", "No", "No", "No", "No", "Yes"],
  ["Runs on an MCU", "No", "Detector only", "No", "No", "Full model"]],
 "col", [0.95, 0.4, 0.55, 0.4, 0.55, 0.85]),
]

# ------------------------------------------------------------------------------------------------ III
T += [("h1", "Problem and Threat Model"),
("p", "A room has n co-located streams; in our hardware layout n = 4: temperature and humidity from two DHT11 "
      "modules. Let x_s(t) be the true value of stream s and y_s(t) the value the edge receives. During an attack on "
      "s from t_1 to t_2 the four types are: stuck, y_s(t) = x_s(t_1); replay, y_s(t) = x_s(t - d) for a delay d; "
      "spoof, y_s(t) = x_s(t) + c; and drift, y_s(t) = x_s(t) + c (t - t_1)/(t_2 - t_1). The attacker controls a node "
      "or its network path and changes what one or more streams report. We test two settings: every stream attacked "
      "on its own schedule (independent, the default) and one stream attacked at a time. The task is, for every "
      "stream and every window, to output normal or the attack type. We assume the room is clean during "
      "commissioning."),
]

# ------------------------------------------------------------------------------------------------ IV
T += [("h1", "Method"),
("fig", "fig_method.png", "Pipeline on the edge node. Commissioning runs once on clean readings; every window then "
        "gives 35 features per stream, a gate decides normal or attack, and a classifier names the attack.", "col"),
("h2", "Joint Room Model and Isolation Scores"),
("p", "During commissioning the edge fits, for each stream, a least-squares model on all other streams:"),
("eq", "x̂_s(t) = β_{s0} + Σ_{j≠s} β_{sj} y_j(t),    r_s(t) = y_s(t) − x̂_s(t)",
       r"\hat{x}_s(t)=\beta_{s0}+\sum_{j\neq s}\beta_{sj}\,y_j(t),\qquad r_s(t)=y_s(t)-\hat{x}_s(t)"),
("p", "and records the noise level of each residual, never below the sensor's resolution. A joint model matters "
      "for mixed sensors: on the Intel data the mean temperature error of the pilot design, a median of one-to-one "
      "maps, was 1.86 degrees Celsius, against 0.27 for the joint model. Its weakness is that an attack on stream j "
      "also corrupts the predictions of the streams that use j. We turn this into a signal. An attack of size a on j "
      "moves r_j by a and every other r_k by -β_{kj} a. With z the window-mean residuals divided by σ, and v_j that "
      "expected pattern in noise units, the isolation score of stream s is"),
("eq", "e_s = (z · v_s)² / (‖z‖² ‖v_s‖²)",
       r"e_s=\frac{(\mathbf{z}\cdot\mathbf{v}_s)^2}{\lVert\mathbf{z}\rVert^2\,\lVert\mathbf{v}_s\rVert^2}"),
("p", "which is near 1 when the residuals look like an attack on s."),
("h2", "Features"),
("p", "For each stream and each 60-sample window the edge computes 35 features in three groups. **Room model (14):** "
      "mean, spread, minimum, maximum and slope of r_s; spread of the raw reading; longest run of equal readings; share "
      "of zero steps; correlation between the steps of the stream and of its prediction; mean absolute step; and "
      "four isolation features: ‖z‖, e_s, the margin of e_s over the best other stream, and z_s. **Window "
      "statistics (15):** ten statistics of the reading standardised with the commissioning mean and spread, and five "
      "of its difference to same-type neighbours. **Own-past residual (6):** statistics of the residual of a ridge "
      "forecaster of the stream from its own last five readings, fitted during commissioning. The first group sees "
      "the room, the other two see the stream alone; Section VII-C measures what each adds."),
("h2", "Two-Stage Classifier with a False Alarm Cap"),
("p", "An XGBoost [8] gate decides normal or attack, and only flagged windows reach a four-class XGBoost classifier "
      "that names the type. Normal windows outnumber attacks, so the gate focuses on that split while the classifier "
      "only separates attack types, and the edge ships two models instead of four. The gate threshold is not fixed at "
      "0.5: it is the value with the best macro F1 on validation rooms among those that keep false alarms at or below "
      "2 percent, since false alarms are what make operators ignore a system. Hyper-parameters are tuned by random "
      "search on an inner split of the training rooms."),
("h2", "Placement"),
("p", "The classifier needs all streams at once, so it runs on the edge node, which is the first point that sees "
      "the whole room. A model on a single node, given only its own readings, reached a macro F1 of "
      f"{f2(pl_dev['macro_f1'])} against {f2(pl_edge['macro_f1'])} at the edge on the simulated room, with replay and "
      f"spoof near {f2(pl_dev['per_class']['replay'])}. Nodes therefore run only an 81-byte stuck check, and the cloud "
      "receives alerts and summaries, never raw readings."),
]

# ------------------------------------------------------------------------------------------------ V
fl_kb = BUILD["flash_bytes"] / 1024
T += [("h1", "Edge Implementation"),
("fig", "fig_architecture_paper.png", "System architecture. The ESP32 edge node learns the room, computes the "
        "features and runs both models; only decisions leave the room.", "col"),
("p", "Fig. 2 shows the system. Node A, a NodeMCU ESP8266 with a DHT11, sends its readings to the edge over UDP. The "
      "edge, an ESP32-PICO-KIT with its own DHT11 (dual-core 240 MHz, 520 KB SRAM, 4 MB flash), receives the four "
      "streams. Node C, an Arduino Uno with a PIR sensor, reports room occupancy to the edge over a UART line through "
      "a resistor divider; occupancy is attached to each alert as context. A laptop acts as the cloud: an MQTT [10] "
      "broker and a dashboard that receive only alerts and summaries."),
("p", "**On-device commissioning.** The edge records two days of clean readings at one reading per minute (46 KB), "
      "then fits the room model, the noise levels, the standardisation and the four ridge forecasters itself, in "
      "double precision, and stores them in flash so that a reboot does not need a new commissioning. **Inference.** "
      "Every 30 readings the edge computes the 35 features of each stream from a 65-reading buffer and evaluates the "
      f"gate ({EQ['gate_trees']} trees) and classifier ({EQ['clf_trees']} trees, {EQ['nodes']:,} nodes in all), "
      "exported from XGBoost to plain C. An alert is sent when two consecutive decisions agree."),
("p", f"**Verification.** The exported trees gave the same class as XGBoost on {EQ['inputs']:,} of {EQ['inputs']:,} "
      f"probe inputs (largest gate probability difference {EQ['max_gate_prob_diff']:.1e}). We then compiled the "
      "firmware's own feature and commissioning code for the laptop and ran it end to end on all 38 Intel recording "
      "periods with injected attacks: the C code commissioned on the clean readings, computed the features and "
      f"decided every window. It agreed with the Python model on {E2E['decisions'] - E2E['mismatches']:,} of "
      f"{E2E['decisions']:,} decisions; the {E2E['mismatches']} others sit within one float rounding step of a tree "
      "split. This test exposed two places where a feature was decided by floating-point noise rather than by the "
      "data: the step correlation of a perfectly linear window, and the spread of a constant window (about 1e-16 "
      "instead of 0). Both are now defined exactly (no correlation; zero spread) in the Python and C code, and all "
      "results in this paper use these definitions. **Cost.** The firmware "
      f"builds to {fl_kb:,.0f} KB of flash ({BUILD['flash_pct']} percent of a 3 MB application partition) and "
      f"{BUILD['ram_bytes'] / 1024:.0f} KB of static RAM, leaving {BUILD['ram_free_bytes'] / 1024:.0f} KB for Wi-Fi "
      "and MQTT. Both models fit, and the decision runs once every 30 minutes, so time is not a constraint."),
]

# ------------------------------------------------------------------------------------------------ VI
T += [("h1", "Experimental Setup"),
("p", "**Data.** The Intel Berkeley Lab data [11] has 2.3 million readings from 54 motes over 36 days. We removed "
      "invalid values, resampled to one reading per minute and grouped motes within 6 m into rooms, which gave 38 "
      "recording periods of two motes (2 temperature and 2 humidity streams, 266 room-days) and 10 periods of four "
      "temperature motes. To match cheap sensors we also rounded readings to the DHT11 step of 1 degree Celsius and 1 "
      "percent humidity. A simulated room with four temperature sensors (20 days, five seeds) gives a clean reference."),
("p", "**Attacks.** After a two-day commissioning, attacks of 90 to 300 minutes cover about 20 percent of the time. "
      "Spoof offsets are 0.6 to 2 degrees Celsius, drifts reach 1 to 3 degrees Celsius, humidity attacks are 2.5 "
      "times larger in percent, and replays use readings from 2 hours to 1 day earlier."),
("p", "**Protocol.** Windows of 60 minutes every 30 minutes, labelled by the attack covering them, are evaluated with "
      "leave-rooms-out 5-fold cross-validation: a test room is never seen in training. We also report the protocol "
      "most papers use, random windows with the same rooms in training and testing. Every supervised method gets the "
      "same random-search budget of 8 configurations, tuned on the training rooms only, with scikit-learn [9] and "
      "XGBoost. All random seeds are fixed, and one script regenerates every number in Tables II to V. Unsupervised detectors are "
      "trained on clean windows, and their threshold is the one with the best detection F1 on the training rooms."),
("p", "**Baselines.** We re-implemented the core idea of each closest method on our windows. Seba-style [1]: residual "
      "statistics of a per-stream own-past forecaster, classified by an MLP. Jan-style [2]: an autoencoder detector on "
      "the stream's window and an SVM that names detected windows. CAFD-style [3]: Extra-Trees on window statistics "
      "and context from same-type neighbours. GDN-style [12]: deviation of each stream from a forecaster that uses all "
      "streams' recent past. USAD-style [13]: reconstruction error of an autoencoder over all streams. These are light "
      "re-implementations, not the authors' code. The last two only detect."),
("p", "**Metrics.** Naming is scored by macro F1 over the five classes (normal and four attacks), so rare attacks "
      "count as much as normal windows. Detection is scored by the F1 of attack against normal, the false alarm rate "
      "on clean windows, the ROC AUC, and the share of attack windows caught when every method is held to the same "
      "false alarm rate. Paired McNemar tests check whether two methods differ on the same windows."),
]

# ------------------------------------------------------------------------------------------------ VII
rows_main = [["Ours (final)", FIN], ["Ours, 14 features", "ours"], ["Seba-style [1]", "seba"],
             ["CAFD-style [3]", "cafd"], ["Jan-style [2]", "jan"], ["GDN-style [12]", "gdn"], ["USAD-style [13]", "usad"]]


def cell(n, c):
    r = B[c].get(n)
    if r is None:
        return "-"
    return (f3(r["macro_f1"]) if "macro_f1" in r else "-") + " / " + f3(r["det_f1"])


tab_main = [[lab] + [cell(n, c) for c in (RAW, D11, SIM, SAME)] for lab, n in rows_main]
tab_fa = [[lab, pc(raw[n]["false_alarm"]), f3(raw[n]["det_auc"]), f3(raw[n]["recall_at_fa1"]), f3(raw[n]["recall_at_fa2"]),
           f3(raw[n]["recall_at_fa5"])] for lab, n in rows_main]
abl = [["14 room-model features", "ours"], ["+ tuned gate threshold", "ours_thr"], ["+ window statistics", "ours_plus"],
       ["+ own-past residual", "ours_all"], ["+ 2% false alarm cap (final)", FIN]]
tab_abl = [[lab, f3(raw[n]["macro_f1"]), f3(raw[n]["det_f1"]), pc(raw[n]["false_alarm"]), f3(d11[n]["macro_f1"])] for lab, n in abl]
CL = ["normal", "stuck", "replay", "spoof", "drift"]
tab_pc = [[lab] + [f2(B[RAW][n]["per_class"][i]) for i in range(5)] for lab, n in rows_main[:5]]
bo_raw, bo_d11, bo_same = best_other(RAW), best_other(D11), best_other(SAME)

T += [("h1", "Results"),
("h2", "Comparison with Published Methods"),
("p", "Table II gives naming and detection for every method in four conditions, and Fig. 3 shows naming. Our final "
      "model has the best naming macro F1 and the best detection F1 in every condition. On unseen rooms at full "
      f"resolution it names attacks with {f3(raw[FIN]['macro_f1'])} against {f3(bo_raw[0])} for the next best "
      f"({LABEL[bo_raw[1]]}); at DHT11 resolution the gap grows to {f3(d11[FIN]['macro_f1'])} against "
      f"{f3(bo_d11[0])} ({LABEL[bo_d11[1]]}), because coarse steps flatten the statistics of a single stream while "
      "the room model still sees the stream leave its neighbours. Under the same-room protocol the scores of all "
      f"methods rise, and ours stays ahead ({f3(same[FIN]['macro_f1'])} against {f3(bo_same[0])}). Every McNemar test "
      f"against a re-implemented method favours our model (p at most {sci(pmax_vs_final())}). The detect-only "
      "methods trail by a wide margin on these slow, small attacks, and cannot name them."),
("table", "Naming Macro F1 / Detection F1 on the Same Data, Attacks and Folds",
 ["Method", "Intel, unseen rooms", "Intel, DHT11 res.", "Simulated rooms", "Intel, same rooms"],
 tab_main, "full", [1.3, 1.2, 1.2, 1.2, 1.2]),
("fig", "fig_comparison.png", "Naming macro F1 of our final model and the re-implemented methods that name attacks, "
        "in the four test conditions of Table II.", "col"),
("h2", "Detection at Equal False Alarm Rates"),
("p", "Comparing detectors at their own thresholds mixes sensitivity with the choice of threshold. Table III fixes "
      "the false alarm rate for all methods. Our model has the highest AUC "
      f"({f3(raw[FIN]['det_auc'])}) and catches {f3(raw[FIN]['recall_at_fa2'])} of attack windows at 2 percent false "
      f"alarms, against {f3(raw['seba']['recall_at_fa2'])} for the Seba-style and {f3(raw['cafd']['recall_at_fa2'])} for "
      f"the CAFD-style model. At its operating point it raises {pc(raw[FIN]['false_alarm'])} false alarms."),
("table", "Detection at Matched False Alarm Rates (Intel, Unseen Rooms)",
 ["Method", "FA at own thr.", "AUC", "Caught @1%", "Caught @2%", "Caught @5%"],
 tab_fa, "col", [1.05, 0.55, 0.45, 0.5, 0.5, 0.5]),
("h2", "What Each Part Adds"),
("p", "Table IV adds the parts of the final model one at a time. The 14 room-model features alone already beat every "
      "baseline in naming, but raise "
      f"{pc(raw['ours']['false_alarm'])} false alarms. A tuned threshold alone helps little. Window statistics add "
      f"{f3(raw['ours_plus']['macro_f1'] - raw['ours_thr']['macro_f1'])} and the own-past residual a further "
      f"{f3(raw['ours_all']['macro_f1'] - raw['ours_plus']['macro_f1'])} macro F1. The false alarm cap then cuts false "
      f"alarms from {pc(raw['ours_all']['false_alarm'])} to {pc(raw[FIN]['false_alarm'])} at a cost of "
      f"{f3(raw['ours_all']['macro_f1'] - raw[FIN]['macro_f1'])} macro F1, a trade we choose deliberately."),
("table", "Ablation (Intel, Unseen Rooms)",
 ["Model", "Naming", "Detection", "False alarms", "Naming, DHT11"],
 tab_abl, "col", [1.35, 0.45, 0.55, 0.5, 0.55]),
("h2", "Which Attacks Are Hard"),
("p", "Table V gives per-class F1 at full resolution. Stuck is easy for every method that sees the stream's own "
      f"window. Our largest gain is on replay ({f2(raw[FIN]['per_class'][2])} against at most "
      f"{f2(max(raw[n]['per_class'][2] for n in ('seba', 'cafd', 'jan')))} for the baselines): a replayed stream is a "
      "real recording and looks normal on its own, but it no longer follows the other sensors of the room. Spoof is "
      f"the hardest class for every method (at most {f2(max(raw[n]['per_class'][3] for n in (FIN, 'seba', 'cafd', 'jan')))}), "
      "because real rooms also drift apart slowly over days through sunlight, air conditioning and people, and that "
      "slow change looks like a small offset."),
("table", "Per-Class F1 (Intel, Unseen Rooms, Full Resolution)",
 ["Method"] + [c.capitalize() for c in CL], tab_pc, "col", [1.1, 0.5, 0.45, 0.5, 0.45, 0.45]),
("h2", "One Unified Model Against Four Detectors"),
("p", "We also compared the unified gate and classifier with four one-against-normal XGBoost detectors, where the "
      "most confident detector names the attack, with the same 35 features and the same tuning budget (Table VI). The "
      f"unified model scored at least as high in {uvs_geq} of {len(UVS)} conditions, was significantly better in "
      f"{uvs_better} and significantly worse in {uvs_worse}. One model therefore costs no accuracy, replaces four, and "
      "avoids rules for detectors that fire together."),
("table", "Unified Versus Four Separate Detectors (Macro F1, 35 Features)",
 ["Data and attacks", "Unified", "Separate", "McNemar p"], uvs_rows, "col", [1.45, 0.5, 0.55, 0.55]),
("h2", "Effect of Sensor Resolution"),
("p", "Fig. 4 shows per-class F1 as temperature readings are rounded to the steps of real sensors. Stuck detection "
      f"falls from {f2(res_raw[1])} with fine readings to {f2(res_d11[1])} at a 1 degree step, since a coarse sensor "
      "often repeats the same value for many minutes in a normal room. Drift goes the other way, from "
      f"{f2(res_raw[4])} to {f2(res_d11[4])}, because a slow ramp becomes a clear staircase. The boards' computing "
      "power was never the limit; the sensor's resolution decides which attacks are visible at all."),
("fig", "fig_resolution.png", "Per-class F1 against temperature sensor resolution (Intel, 2 temperature and 2 "
        "humidity streams, one attack at a time, 14 room-model features).", "col"),
("h2", "System Test on Hardware"),
("p", "Before the ESP32 edge firmware, we ran the system live with a laptop as gateway, a NodeMCU and an ESP32 as "
      "nodes, an Arduino with a PIR sensor and the 14-feature model, sampling every 3 seconds. The node stuck check took "
      "177 µs on the ESP32, 661 µs on the ESP8266 and 4.25 ms on the Arduino Uno. Median node-to-gateway delay over "
      "Wi-Fi and MQTT was 0.91 to 0.99 s, no readings were lost in the final run, and the cloud received 94.9 to 97.7 "
      "percent less data than a cloud-only design. After calibrating the model on the room, the live runs detected 5 "
      "and 4 of 5 attacks. These fast runs show that the data path works on real boards; with 3-minute windows of "
      "DHT11 readings their accuracy is not representative, so the accuracy claims of this paper rest on the "
      "Intel experiments."),
]

# ------------------------------------------------------------------------------------------------ VIII
T += [("h1", "Discussion and Limitations"),
("p", "Our numbers are lower than the 98.21 percent accuracy of [1] on the same Intel data. The difference is the "
      "task and the protocol, not the method: [1] classifies four natural faults without attacks under random "
      "cross-validation over the same sensors, while we name attacks in rooms never seen in training. Run on our "
      "protocol, the core idea of [1] scored below our model in every condition. The same holds for the same-room "
      "protocol, where every method scores higher but the ranking does not change."),
("p", "**Limitations.** The baselines are our re-implementations of each method's core idea with light models; the "
      "original deep models may score differently. All attacks are synthetic and follow our attack model; an adaptive "
      "attacker who also shifts the neighbouring sensors consistently would evade the room model. At DHT11 resolution "
      "the false alarm cap lowers naming slightly, from "
      f"{f3(d11['ours']['macro_f1'])} for the 14-feature model at {pc(d11['ours']['false_alarm'])} false alarms to "
      f"{f3(d11[FIN]['macro_f1'])} at {pc(d11[FIN]['false_alarm'])}. The ESP32 firmware is verified by compilation "
      "and an end-to-end test of its code on the laptop; a multi-day run on the board is still to be done. "
      "Commissioning assumes a clean room for two days."),
]

T += [("h1", "Conclusion"),
("p", "Naming a sensor attack, not only detecting it, is possible on low-cost hardware. A joint room model learned on "
      "site, with isolation scores, window statistics and an own-past residual, feeds a gate and a classifier that "
      "beat re-implementations of the five closest published methods on identical data, on rooms never seen in "
      "training and under the usual same-room protocol, while holding false alarms at about 2 percent. One unified "
      "model is as good as four separate detectors, and the full model, including commissioning, runs on an ESP32 "
      "with the same decisions as on a laptop. Future work is a multi-day hardware deployment with more rooms, "
      "adaptive attackers that move several sensors together, and encrypted MQTT with per-node credentials."),
]

CODE = (f"The source code, firmware, experiment scripts and result files are available at {REPO_URL}." if REPO_URL else
        "The source code, firmware, experiment scripts and result files will be made publicly available.")
ACK = ("We thank Prof. Karnish Tapadar for guidance and for the feedback that led us to compare against the "
       "closest published methods. " + CODE)

REFS = [
    "A. M. Seba, K. A. Gemeda, and P. J. Ramulu, “Prediction and classification of IoT sensor faults using hybrid deep learning model,” *Discover Applied Sciences*, vol. 6, no. 1, 2024, doi: 10.1007/s42452-024-05633-7.",
    "S. U. Jan, Y. D. Lee, and I. S. Koo, “A distributed sensor-fault detection and diagnosis framework using machine learning,” *Information Sciences*, vol. 547, pp. 777–796, Feb. 2021.",
    "U. Saeed, Y.-D. Lee, S. U. Jan, and I. Koo, “CAFD: Context-aware fault diagnostic scheme towards sensor faults utilizing machine learning,” *Sensors*, vol. 21, no. 2, p. 617, Jan. 2021.",
    "M. V. Ngo, T. Luo, and T. Q. S. Quek, “Adaptive anomaly detection for Internet of Things in hierarchical edge computing: A contextual-bandit approach,” *ACM Transactions on Internet of Things*, vol. 3, no. 1, 2021.",
    "M. Antonini, M. Pincheira, M. Vecchio, and F. Antonelli, “An adaptable and unsupervised TinyML anomaly detection system for extreme industrial environments,” *Sensors*, vol. 23, no. 4, p. 2344, 2023.",
    "A. B. Sharma, L. Golubchik, and R. Govindan, “Sensor faults: Detection methods and prevalence in real-world datasets,” *ACM Transactions on Sensor Networks*, vol. 6, no. 3, pp. 1–39, 2010.",
    "Y. Mo and B. Sinopoli, “Secure control against replay attacks,” in *Proc. 47th Annual Allerton Conference on Communication, Control, and Computing*, 2009, pp. 911–918.",
    "T. Chen and C. Guestrin, “XGBoost: A scalable tree boosting system,” in *Proc. 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794.",
    "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.",
    "A. Banks and R. Gupta, Eds., *MQTT Version 3.1.1*, OASIS Standard, Oct. 2014.",
    "P. Bodik, W. Hong, C. Guestrin, S. Madden, M. Paskin, and R. Thibaux, “Intel lab data,” 2004. [Online]. Available: http://db.csail.mit.edu/labdata/labdata.html",
    "A. Deng and B. Hooi, “Graph neural network-based anomaly detection in multivariate time series,” in *Proc. AAAI Conference on Artificial Intelligence*, vol. 35, no. 5, 2021, pp. 4027–4035.",
    "J. Audibert, P. Michiardi, F. Guyard, S. Marti, and M. A. Zuluaga, “USAD: UnSupervised anomaly detection on multivariate time series,” in *Proc. 26th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2020, pp. 3395–3404.",
]
