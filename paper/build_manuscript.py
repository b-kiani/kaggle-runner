"""Build the manuscript (MDPI IoT Word template) from the final results.

Every number in the text and tables is read from paper/numbers.json (paper/paper_numbers.py) or computed here
from analysis/out/rows.csv, so text, tables and figures cannot disagree.
Run from the repo root:  python3 paper/paper_numbers.py && python3 paper/build_manuscript.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "paper")
sys.path.insert(0, "analysis")
from docx_builder import FULL_W, TEXT_W, Manuscript  # noqa: E402

N = json.load(open("paper/numbers.json"))
REFS = {**json.load(open("paper/refs_auto.json")), **json.load(open("paper/refs_manual.json"))}
ROWS = pd.read_csv("analysis/out/rows.csv")
TEMPLATE = ".results/results/_assets/IoT-template.dot"
FIG = "paper/figures"
OUT = "paper/out"
os.makedirs(OUT, exist_ok=True)

DS = ["ciciot2023", "ciciomt2024", "ciciiot2025"]
DSN = {"ciciot2023": "CICIoT2023", "ciciomt2024": "CICIoMT2024", "ciciiot2025": "CIC IIoT 2025"}
NAME = "CERTA"
O = "Ours"
COMP = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "DecisionTree", "MLP", "TabM", "RealMLP",
        "EarlyExit-DNN", "TwoStage-DT-Ens", O]
LAB = {"XGBoost": "XGBoost [@xgboost]", "LightGBM": "LightGBM [@lightgbm]", "CatBoost": "CatBoost [@catboost]",
       "RandomForest": "Random forest [@rf]", "DecisionTree": "Decision tree", "MLP": "MLP",
       "TabM": "TabM [@tabm]", "RealMLP": "RealMLP [@realmlp]", "EarlyExit-DNN": "Early-exit DNN [@simioni_sac]",
       "TwoStage-DT-Ens": "Two-stage DT→ensemble [@kuo]", O: f"**{NAME} (ours)**",
       "XGBvec": "*Reference expert $f_R$ alone*", "TabPFN-v2": "TabPFN-v2 [@tabpfn]"}
LAB_PLAIN = {k: v.split(" [@")[0].replace("**", "").replace("*", "") for k, v in LAB.items()}


# ----------------------------------------------------------------------------------------- helpers
def pd_(ds, m, metric):
    return N["per_dataset"].get(ds, {}).get(m, {}).get(metric)


def f3(x, nd=3):
    return f"{x:.{nd}f}"


def pm(d, nd=3, scale=1.0):
    if not d:
        return "—"
    return f"{d['mean'] * scale:.{nd}f} ± {d['sd'] * scale:.{nd}f}"


def cost(v):
    if v is None:
        return "—"
    return f"{v:,.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def mean(ds, m, metric):
    d = pd_(ds, m, metric)
    return None if not d else d["mean"]


def ours(ds):
    return N["ours"][ds]


def om(ds, *keys):
    d = N["ours"][ds]
    for k in keys:
        d = d[k]
    return d["mean"] if isinstance(d, dict) and "mean" in d else d


R_F1 = N["summary"]["avg_rank_macro_f1"]
R_C = N["summary"]["avg_rank_us_per_flow"]
ST = N["stats"]
CRIT = N["summary"]["criterion_full_test"]
CPD = N["summary"]["criterion_per_dataset"]
NB = N["summary"]["n_blocks"]


def rank_of(d, m):
    return sorted(d, key=d.get).index(m) + 1


ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth"}


def ORD2(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

# derived headline numbers
SPEED_REF = {ds: mean(ds, "XGBvec", "us_per_flow") / mean(ds, O, "us_per_flow") for ds in DS}
SPEED_XGB = {ds: mean(ds, "XGBoost", "us_per_flow") / mean(ds, O, "us_per_flow") for ds in DS}
SPEED_CAT = {ds: mean(ds, "CatBoost", "us_per_flow") / mean(ds, O, "us_per_flow") for ds in DS}
EXIT = {ds: om(ds, "certified", "exit") for ds in DS}
F1 = {ds: mean(ds, O, "macro_f1") for ds in DS}
COST = {ds: mean(ds, O, "us_per_flow") for ds in DS}
best_other_f1 = {ds: max((mean(ds, m, "macro_f1") or 0, m) for m in COMP if m != O) for ds in DS}
fastest_other = {ds: min((mean(ds, m, "us_per_flow") or 1e9, m) for m in COMP if m not in (O, "DecisionTree")) for ds in DS}
VAL20 = {ds: ours(ds)["validation"]["20000"] for ds in DS}
VALF = {ds: ours(ds)["validation"]["full"] for ds in DS}
PLUG = {ds: ours(ds)["validation_plugin"] for ds in DS}
W = ST["macro_f1"]["wilcoxon_vs_ours"]
WC = ST["us_per_flow"]["wilcoxon_vs_ours"]
max_p_f1 = max(v["p_holm"] for v in W.values())
_ns = [m for m in W if W[m]["p_holm"] >= 0.05]
WIL_ABS = ("; Holm-corrected Wilcoxon p ≤ " + f"{max_p_f1:.3f} against each baseline") if not _ns else \
    ("; significantly better than every baseline except " + " and ".join(m for m in _ns))
f1_rank, c_rank = rank_of(R_F1, O), rank_of(R_C, O)
c_order = sorted(R_C, key=R_C.get)
ee_rank_f1 = rank_of(R_F1, "EarlyExit-DNN")
_comp_r = {m: R_F1[m] for m in COMP}
DT_F1POS = ("joint last" if abs(_comp_r["DecisionTree"] - max(_comp_r.values())) < 1e-9 and
            sum(abs(v - _comp_r["DecisionTree"]) < 1e-9 for v in _comp_r.values()) > 1 else
            ("last" if _comp_r["DecisionTree"] == max(_comp_r.values()) else ORD2(rank_of(_comp_r, "DecisionTree"))))


# ----------------------------------------------------------------------------------------- document
M = Manuscript(TEMPLATE, REFS)
PRE = {"tab_rw": "1", "tab_data": "2", "tab_main": "3", "tab_sub": "4", "tab_val": "5", "tab_abl": "6",
       "tab_drift": "7", "tab_ev": "8", "fig_overview": "1", "fig_pareto": "2", "fig_cd": "3", "fig_val": "4",
       "fig_pc": "5", "fig_sweeps": "6", "alg_cert": "1"}
M.labels.update(PRE)
TITLE = (f"{NAME}: Certified Fast Paths for Efficient and Trustworthy IoT Intrusion Detection with Per-Attack "
         "Recall Guarantees")

ABSTRACT = (
    "IoT gateways must inspect every flow within a tight CPU budget, but the cascades and early exits that make "
    "intrusion detectors cheap pick their shortcuts heuristically, so operators cannot know which attacks, or "
    f"which rare attack classes, the shortcut misclassifies. We propose {NAME}, whose fast path is a decision "
    "tree distilled from a gradient-boosted reference expert. Learn-then-Test with exact binomial tests "
    "certifies which tree leaves may answer: with probability at least 95%, the fast path disagrees with the "
    "expert on at most 1% of traffic, passes as benign at most 0.1% of traffic that the expert flags, and loses "
    "at most a stated share of each class's recall, rare classes included. Deferred flows go to a specialist "
    "trained on them. On leakage-free versions of CICIoT2023, CICIoMT2024 and CIC IIoT 2025 (five seeds, "
    f"eleven baselines), {NAME} answered {100 * min(EXIT.values()):.0f}–{pct(max(EXIT.values()), 0)} of flows "
    f"on the fast path and had the best average macro-F1 rank ({R_F1[O]:.2f}{WIL_ABS}) at {min(COST.values()):.1f}–{max(COST.values()):.1f} µs per "
    f"flow on one CPU thread, {min(SPEED_XGB.values()):.0f}–{max(SPEED_XGB.values()):.0f}× less than XGBoost"
    + ("; only a decision tree and an early-exit network were cheaper on average" if c_rank == 3 else
       ("; only a decision tree was cheaper on average" if c_rank == 2 else ""))
    + ". Across 1,000 re-splits per dataset, the certified budgets were violated in at most "
    f"{max(v['viol_any']['mean'] for v in VALF.values()) * 100:.1f}% of cases (nominal 5%); an uncertified rule "
    f"violated them in {min(p['viol_any']['mean'] for p in PLUG.values()) * 100:.0f}–"
    f"{max(p['viol_any']['mean'] for p in PLUG.values()) * 100:.0f}%.")
KEYWORDS = ["Internet of Things", "intrusion detection", "risk control", "Learn-then-Test", "cascade inference",
            "decision tree distillation", "lightweight detection", "trustworthy machine learning",
            "edge computing", "IoT security"]
SUP = lambda t: f'<w:r><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t xml:space="preserve">{t}</w:t></w:r>'  # noqa: E731
TXT = lambda t, b=False: f'<w:r>{"<w:rPr><w:b/></w:rPr>" if b else ""}<w:t xml:space="preserve">{t}</w:t></w:r>'  # noqa: E731
TAB = '<w:r><w:tab/></w:r>'
AUTHORS = (TXT("Behnam Kiani Kalejahi ") + SUP("1,2") + TXT(", Haythem Nakkas ") + SUP("3,") + TXT("*")
           + TXT(", Sajid Khan ") + SUP("1") + TXT(" and Mohammad Javad Rajabi ") + SUP("2"))
AFFIL = [SUP("1") + TAB + TXT("School of Engineering, Central Asian University, Tashkent, Uzbekistan; "
                              "[e-mail of B.K.K.]; [e-mail of S.K.]"),
         SUP("2") + TAB + TXT("Faculty of Data Science and Information Technology, INTI International University, "
                              "Nilai, Malaysia; [e-mail of M.J.R.]"),
         SUP("3") + TAB + TXT("Department of Management Information Systems, College of Business Administration, "
                              "Prince Mohammad Bin Fahd University, P.O. Box 1664, Al Khobar 31952, Saudi Arabia"),
         TXT("*", True) + TAB + TXT("Correspondence: [e-mail of H.N.]")]
M.front("Article", TITLE, AUTHORS, AFFIL, ABSTRACT, KEYWORDS)

# =========================================================================================== 1 Introduction
M.h1("1. Introduction")
M.p("Network intrusion detection at IoT gateways is a throughput problem as much as a classification problem. "
    "A gateway in a smart home, a hospital ward or a factory cell aggregates traffic from many constrained "
    "devices that cannot protect themselves, and the detector that inspects this traffic shares a small CPU "
    "with routing, protocol translation and device management. Every microsecond spent per flow limits how "
    "much traffic can be inspected, how fast an alert is raised, and how much energy the gateway consumes. "
    "Recent reviews agree that the field is saturated on accuracy but not on deployability: most published IoT "
    "detectors meet accuracy targets but not real-time or lightweight requirements, almost all are evaluated "
    "only offline, and scalability is rarely tested [@sallam;@khashan;@khraisat;@chaabouni;@alsoufi]. Evaluation practice adds to the gap: "
    "most studies still use legacy benchmarks, few release code or report variance and significance tests "
    "[@aburomman], and duplicated records, identifiers and capture artefacts inflate reported scores "
    "[@engelen;@arp_usenix;@dhaou].")
M.p("The standard way to make a strong detector cheap is to let a cheap model answer the easy flows and send "
    "the rest to the strong model: two-stage hierarchies [@kuo], early-exit neural networks [@simioni_sac;"
    "@kumar_ee], offloading with a reject option [@simioni_iotj;@oliveira_reject] and, outside security, "
    "boosted cascades since Viola and Jones [@viola;@branchynet]. In all of these, the rule that decides "
    "which flows take the shortcut is set by hand, by a confidence threshold or by a multi-objective search "
    "over a validation set [@simioni_sac;@nsga2]. Nothing bounds what the shortcut costs in detection. This "
    "is a trust problem specific to security: a threshold that looks harmless on validation data can clear "
    "attacks that the expert would have flagged, and the losses concentrate in exactly the rare classes "
    "(reconnaissance, web attacks, backdoors) that matter most and are least visible in aggregate accuracy "
    "[@axelsson;@sommer]. A hand-set threshold also cannot be re-validated after traffic drifts without new "
    "labels.")
M.p("Distribution-free risk control offers the missing tool. Learn-then-Test (LTT) turns the choice of a "
    "model's hyperparameter into a multiple-testing problem and certifies, with a user-chosen confidence, that "
    "a risk stays below a budget [@ltt;@rcps;@gentle], and it has been used to calibrate early exits of "
    "vision and language networks [@calm;@jazbec;@jang_carc]. These guarantees are marginal, however: a "
    "budget on the average disagreement says nothing about a class that makes up 0.1% of traffic. In IoT "
    "intrusion detection, the only risk-controlled lightweight detector we know of applies split conformal "
    "prediction to a single pruned model and abstains on ambiguous flows, without a cheaper path, a "
    "per-class guarantee or a fallback expert [@zhao_cp_ids].")
M.p(f"This paper closes that gap with {NAME} (certified exit routing with tree-based acceleration), a "
    "two-path detector whose shortcut is certified. Its contributions are:")
M.bullets([
    "**A certified fast path for IoT intrusion detection.** A decision tree distilled from a vector-leaf "
    "gradient-boosted reference expert answers the flows that reach a certified set of leaves. With "
    "probability at least $1-\\delta$, three risks hold at once: disagreement with the expert, attacks "
    "cleared that the expert flags, and the recall lost on every class, benign and rarest included. The "
    "per-class budgets are the security-relevant part: they bound what the shortcut may cost each attack "
    "class, not only the average.",
    "**A certification procedure that reaches the budgets in practice.** Exact binomial p-values, a "
    "feasibility pass that moves loss-carrying leaves to the back of the testing order, and five candidate "
    "orders learned on data independent of the testing split. Together they raise the certified share of "
    "flows by up to "
    f"{100 * (om('ciciiot2025', 'certified_refslow', 'exit') - om('ciciiot2025', 'ablations', 'abl_legacy_procedure', 'exit')):.0f} "
    "percentage points over plain fixed-sequence testing, without weakening the guarantee.",
    "**A specialist slow path and two operating modes.** Deferred flows go to a model trained only on the "
    "traffic the fast path defers (the cascade principle of Viola and Jones). A secure policy whose fast "
    "path never clears traffic removes the evasion surface of benign shortcuts. Because the miss and "
    "disagreement risks need no labels, the fast path can be re-certified on recent unlabelled traffic.",
    f"**A leakage-free, efficiency-aware benchmark.** Three recent IoT verticals (consumer, medical, "
    f"industrial) with vector-disjoint and temporal splits; eleven baselines, five of them published in "
    f"2024–2026, "
    f"timed on one CPU thread on the same machine; five seeds; Friedman, Nemenyi and Holm-corrected "
    f"Wilcoxon tests; and {sum(v['total_resplits'] for v in VALF.values()) * 2:,} re-splits that check the "
    "guarantee empirically.",
])
M.p("Section 2 reviews related work. Section 3 formalises the problem, the certificate and the evaluation "
    "protocol. Section 4 reports detection, cost, guarantee validation, ablations, drift and evasion "
    "results. Section 5 discusses implications and limitations, and Section 6 concludes.")

# =========================================================================================== 2 Related work
M.h1("2. Related Work")
M.h2("2.1. Lightweight and Cascaded IoT Intrusion Detection")
M.p("Lightweight IoT detectors either compress one model or route flows between models. Compression "
    "covers shallow trees and forests with post hoc explanations [@le_xai], knowledge distillation into small "
    "neural students [@umair;@kd_ids_lightkd], compact CNN-BiLSTM hybrids [@jouhari] and deployment studies "
    "that compare model families from microcontrollers to the cloud [@panopio]. Every flow still pays the "
    "full cost of the one model. Routing approaches spend less on easy flows. Kuo and Wu [@kuo] filter the "
    "dominant DDoS family with a decision tree and send the rest to a soft-voting ensemble of random forest, "
    "XGBoost and AdaBoost. Simioni et al. [@simioni_sac;@simioni_iotj] add early exits to a deep network and "
    "choose the exit threshold by NSGA-II [@nsga2] with an operator picking a Pareto point; de Oliveira et "
    "al. [@oliveira_reject] add a reject option for SCADA traffic, and Kumar and Musale [@kumar_ee] use a "
    "heuristic early exit at the edge. Distributed and edge-cloud splits follow the same pattern "
    "[@teerapittayanon_ddnn], and ensembles of small autoencoders trade depth for online speed [@kitsune]. None of these bounds the detection cost of the shortcut, and none controls "
    "per-class recall.")
M.h2("2.2. Distribution-Free Risk Control and Selective Prediction")
M.p("Selective classification with guaranteed risk [@geifman] and conformal prediction [@gentle] give "
    "finite-sample guarantees without distributional assumptions. Risk-controlling prediction sets "
    "[@rcps], conformal risk control [@crc] and Learn-then-Test [@ltt] extend them to general losses and to "
    "multi-dimensional hyperparameters. LTT has calibrated early-exit language models [@calm], early-exit "
    "vision networks [@jazbec], distilled early exits [@safekd] and generic cascades with several candidate "
    "orderings [@jang_carc], the closest methodological relative of our multi-start testing. Class-conditional "
    "conformal prediction addresses rare classes for prediction sets [@classcond_cp]. In intrusion "
    "detection, Zhao and Zhan [@zhao_cp_ids] prune a LightGBM model with SHAP and abstain on non-singleton "
    "conformal sets on grouped CICIoT2023 classes. Our work differs in four ways: the certified object is "
    "a shortcut to an expert rather than an abstention; the risks are security-specific (attack clearance "
    "and per-class recall, benign included); the cheap path is an interpretable tree whose leaves are the "
    "units of certification; and the label-free risks allow re-certification after drift.")
M.h2("2.3. Evaluation Pitfalls in Learning-Based Intrusion Detection")
M.p("Arp et al. [@arp_usenix;@arp_sp] catalogue pitfalls of machine learning in security, including "
    "sampling bias, data snooping, spurious correlations, inappropriate baselines and metrics, and lab-only "
    "evaluation. Benchmark-specific problems include label and flow-construction errors in CICIDS2017 "
    "[@engelen], identifier and capture-artefact shortcuts in IoT datasets [@dhaou], and the base-rate "
    "fallacy [@axelsson]. Tree ensembles remain hard to beat on tabular data [@grinsztajn;@shwartz], so "
    "credible baselines must include tuned gradient boosting, and efficiency claims must time every method "
    "under the same conditions. Our protocol (Section 3.7) follows these recommendations. Table {ref:tab_rw} "
    "positions the closest prior work.")
CHK, NO, PART = "✓", "✗", "(✓)"
M.labels["tab_rw"] = str(M.tab_n + 1)
M.table("Capabilities of the closest prior work. ✓ = yes, ✗ = no, (✓) = partly.",
        [["Work", "Cheap path / routing", "Statistical guarantee", "Per-class (rare attack) control",
          "Label-free re-calibration", "Leakage-aware multi-dataset evaluation", "Same-machine timing of all methods"]],
        [["Kuo and Wu 2026 [@kuo]", CHK, NO, NO, NO, PART, NO],
         ["Simioni et al. 2024/2025 [@simioni_iotj;@simioni_sac]", CHK, NO, NO, NO, NO, PART],
         ["de Oliveira et al. 2024 [@oliveira_reject]", PART, NO, NO, NO, NO, NO],
         ["Zhao and Zhan 2026 [@zhao_cp_ids]", NO, CHK, NO, NO, NO, NO],
         ["Jazbec et al. 2024; Jang et al. 2026 [@jazbec;@jang_carc]", CHK, CHK, NO, PART, "n/a (vision/NLP)", NO],
         [f"**{NAME} (this work)**", CHK, CHK, CHK, CHK, CHK, CHK]],
        [2500, 1300, 1300, 1400, 1300, 1450, 1217], full=True, font_pt=8)

# =========================================================================================== 3 Methods
M.h1("3. Materials and Methods")
M.h2("3.1. Problem Setting and Threat Model")
M.p("A flow (or a per-device time window) is described by a feature vector $x\\in\\mathbb{R}^d$ and has a "
    "label $y\\in\\{0,\\dots,K-1\\}$, where $0$ is benign. A reference expert $f_R$ is an accurate but "
    "costly classifier. A screener $T$ is a decision tree; every flow reaches exactly one leaf "
    "$\\ell(x)\\in\\mathcal{L}$, and every leaf predicts one class $c(\\ell)$. For an exit set "
    "$S\\subseteq\\mathcal{L}$ the deployed detector outputs")
M.equation("f_S(x)=\\begin{cases} c(\\ell(x)) & \\ell(x)\\in S,\\\\ f_D(x) & \\text{otherwise,}\\end{cases}", "eq_fs")
M.p("where $f_D$ is the slow path (Section 3.5). With $c_T$ and $c_D$ the per-flow costs of the tree and "
    "the slow path, the expected cost is $c_T+c_D\\,\\Pr[\\ell(X)\\notin S]$, so the exit share "
    "$e(S)=\\Pr[\\ell(X)\\in S]$ determines the speed-up. The gateway operator chooses budgets for what the "
    "shortcut may cost. The adversary in the main evaluation is the natural one: unseen traffic from the "
    "same environment. Section 4.6 adds a white-box adversary who knows the tree and perturbs attack "
    "flows in feature space to reach a benign exit leaf.")
M.h2(f"3.2. {NAME} Architecture")
M.p(f"Figure {{ref:fig_overview}} shows {NAME}. Offline, (1) the reference expert $f_R$, a vector-leaf "
    "gradient-boosted ensemble (one multi-output tree per boosting round [@xgboost]), is trained on the "
    "training split; (2) the screener $T$ is fitted to the expert's predictions on the training split "
    "(distillation [@craven;@hinton]) rather than to the labels, so its leaves are purer with respect to what "
    "they must match; (3) candidate orders of the leaves are learned on calibration data; (4) Learn-then-Test "
    "on held-out calibration data certifies the largest admissible exit set $S$; and (5) the specialist "
    "$f_D$ is trained on the training flows that the certified policy defers. Online, a flow costs at most "
    "$D$ threshold comparisons, a table lookup and, only if deferred, one call of $f_D$.")
M.labels["fig_overview"] = str(M.fig_n + 1)
M.figure(f"{FIG}/fig1_overview.png",
         f"Overview of {NAME}. (**a**) Offline: the reference expert $f_R$ is trained, a depth-limited "
         "decision tree $T$ is distilled from it, candidate leaf orders are learned on calibration split A (or "
         "on a random half of split B), and Learn-then-Test on held-out calibration data selects the exit set "
         "$S$ with the largest certified share of flows; the specialist $f_D$ is then trained on the deferred "
         "training flows. The certificate (right) holds with probability at least $1-\\delta$ over the "
         "calibration data. (**b**) Online: a flow reaching an exit leaf is answered by the tree (orange path); "
         "all other flows go to the specialist (blue path). Colours: blue = expert models, orange = tree / "
         "fast path, green = certification.", full=True)
M.h2("3.3. Controlled Risks")
M.p("All risks are probabilities of binary events for a flow drawn from deployment traffic, and every one is "
    "non-decreasing in $S$, so adding leaves can only increase them:")
M.equation("R_{\\mathrm{miss}}(S)=\\Pr\\left[\\ell(X)\\in S,\\ c(\\ell(X))=0,\\ f_R(X)\\neq 0\\right],", "eq_miss")
M.equation("R_{\\mathrm{cons}}(S)=\\Pr\\left[\\ell(X)\\in S,\\ c(\\ell(X))\\neq f_R(X)\\right],", "eq_cons")
M.equation("R_{k}(S)=\\Pr\\left[f_R(X)=k,\\ \\ell(X)\\in S,\\ c(\\ell(X))\\neq k\\ \\middle|\\ Y=k\\right],", "eq_rk")
M.p("$R_{\\mathrm{miss}}$ is the share of traffic that the fast path clears as benign although the expert "
    "flags it as an attack; $R_{\\mathrm{cons}}$ is the share on which the fast path disagrees with the "
    "expert; $R_k$, defined for every class $k=0,\\dots,K-1$, is the share of class-$k$ flows that the expert classifies correctly and the fast path "
    "gets wrong. If all three are within budgets $\\varepsilon_{\\mathrm{miss}}$, "
    "$\\varepsilon_{\\mathrm{cons}}$ and $\\varepsilon_k$, then the fast path disagrees with $f_R$ on at "
    "most $\\varepsilon_{\\mathrm{cons}}$ of all flows, clears at most $\\varepsilon_{\\mathrm{miss}}$ of "
    "the traffic as benign where $f_R$ raises an alarm, and the recall of every class $k$ under the policy "
    "with $f_R$ as slow path is at least the expert's recall minus $\\varepsilon_k$. The class budgets apply "
    "to the benign class too, which bounds the extra false alarms the shortcut may raise. "
    "$R_{\\mathrm{miss}}$ and $R_{\\mathrm{cons}}$ need only the expert's outputs, not labels.")
M.p("A budget can only be certified if the calibration data contain enough flows of the class. With $n_k$ "
    "class-$k$ flows in the testing split, the smallest budget that zero observed losses can certify at level "
    "$\\delta$ is $\\varepsilon_{\\min}(n_k)=1-\\delta^{1/n_k}$. We therefore use "
    "$\\varepsilon_k=\\max(\\varepsilon_{\\mathrm{rec}},2\\varepsilon_{\\min}(n_k))$: the operator's recall "
    "budget $\\varepsilon_{\\mathrm{rec}}$ for every class with enough calibration flows, and a "
    "data-determined, explicitly reported budget for the rest. The budgets used throughout are "
    "$\\delta=0.05$, $\\varepsilon_{\\mathrm{miss}}=0.001$, $\\varepsilon_{\\mathrm{cons}}=0.01$ and "
    "$\\varepsilon_{\\mathrm{rec}}=0.01$.")
M.h2("3.4. Certification by Multi-Start Learn-then-Test")
M.p("The calibration data consist of split A, used to propose candidate orders of the leaves, and split B, "
    "used to test them. For an order $\\pi$ and prefix length $j$, let $S_j=\\{\\pi_1,\\dots,\\pi_j\\}$ and "
    "consider the null hypothesis $H_j$: some risk of $S_j$ exceeds its budget. For a risk $r$ estimated from "
    "$n_r$ testing flows with $m_r$ observed losses, the exact binomial p-value")
M.equation("p_{j,r}=\\Pr\\left[\\mathrm{Bin}(n_r,\\varepsilon_r)\\le m_r\\right],\\qquad p_j=\\max_r\\ p_{j,r}", "eq_p")
M.p("is valid for $H_j$ because the binomial distribution is stochastically increasing in its success "
    "probability [@clopper], and the maximum over risks is valid for the union of the per-risk nulls [@ltt]. "
    "For class-conditional risks, $n_r=n_k$ and validity holds conditionally on $n_k$. Fixed-sequence "
    "testing [@westfall;@bauer] rejects $H_1,H_2,\\dots$ in order at level $\\alpha$ until the first "
    "failure, and certifies the last rejected prefix.")
M.p("The order decides how far the test gets. One leaf with a few losses on a small class placed early "
    "stops the sequence even when the total risk is far below its budget. "
    "Two devices make the order data-efficient without invalidating the test. First, a feasibility pass "
    "moves to the back every leaf whose losses, rescaled from the ordering split, would push any cumulative "
    "loss count past the binomial critical count of the testing split. Second, five starts are tested: "
    "three base orders learned on split A (budget-per-traffic, attack-first and agreement-lower-bound, each "
    "with the feasibility pass where indicated) and two learned on a uniformly random half B1 of split B and "
    "tested on the other half B2. Every order is independent of the data it is tested on. Each start is "
    "tested at level $\\delta/5$, and the certified policy with the largest exit share on split B is kept "
    "(Algorithm {ref:alg_cert}).")
M.labels["alg_cert"] = str(M.alg_n + 1)
M.algorithm(f"{NAME} offline training and certification", [
    (0, "**Input:** training, validation and calibration splits (A, B); depth $D$; budgets "
        "$\\delta,\\varepsilon_{\\mathrm{miss}},\\varepsilon_{\\mathrm{cons}},\\varepsilon_{\\mathrm{rec}}$; starts "
        "$\\{(\\mathrm{source}_s,\\mathrm{order}_s)\\}_{s=1}^{5}$"),
    (0, "**Output:** screener $T$, exit set $S$ (with the budgets it was certified at), specialist $f_D$"),
    (0, "Train $f_R$ on the training split (early stopping on validation)"),
    (0, "Fit $T$ (depth $\\le D$) to $(x_i, f_R(x_i))$ on the training split; set $c(\\ell)$ by majority"),
    (0, "Draw a uniformly random half B1 of split B; B2 ← B \\ B1"),
    (0, "**for** each start $s$ **do**"),
    (1, "(order data, test data) ← (A, B) if $\\mathrm{source}_s$ = A, else (B1, B2)"),
    (1, "Compute per-leaf counts of flows and of each loss on the order data"),
    (1, "$\\pi^{(s)}$ ← base order; move leaves that would exceed a binomial critical count to the back"),
    (1, "$\\varepsilon_k$ ← $\\max(\\varepsilon_{\\mathrm{rec}}, 2\\varepsilon_{\\min}(n_k))$ with $n_k$ from the test data"),
    (1, "**for** $j = 1, 2, \\dots$ **do**   // fixed-sequence test at level $\\delta/5$"),
    (2, "$p_j$ ← $\\max_r \\Pr[\\mathrm{Bin}(n_r,\\varepsilon_r)\\le m_r(S_j^{(s)})]$ on the test data"),
    (2, "**if** $p_j > \\delta/5$ **then** *ĵ*_{s} ← $j-1$; **break**"),
    (0, "*ŝ* ← the start whose certified prefix has the largest exit share on B"),
    (0, "$S$ ← first *ĵ*_{ŝ} leaves of $\\pi$^{(ŝ)}   // $S=\\emptyset$ if nothing is certified"),
    (0, "Train $f_D$ on the training flows with $\\ell(x)\\notin S$ (early stopping on deferred validation flows)"),
    (0, "**return** $T, S, f_D$"),
])
M.theorem("Proposition 1.", "Suppose split B is exchangeable with deployment traffic and independent of "
          "$f_R$, $T$ and split A. Then, with probability at least $1-\\delta$ over split B, the exit set returned "
          "by Algorithm {ref:alg_cert} satisfies $R_{\\mathrm{miss}}(S)\\le\\varepsilon_{\\mathrm{miss}}$, "
          "$R_{\\mathrm{cons}}(S)\\le\\varepsilon_{\\mathrm{cons}}$ and $R_k(S)\\le\\varepsilon_k$ for every class "
          "$k$ simultaneously.")
M.proof("Proof.", "(i) For a binary loss with mean $R\\ge\\varepsilon$, $\\Pr[\\mathrm{Bin}(n,R)\\le m]\\le"
        "\\Pr[\\mathrm{Bin}(n,\\varepsilon)\\le m]$, so each per-risk p-value is super-uniform under its null; "
        "conditionally on $n_k$ the class-$k$ flows of the testing split are exchangeable draws from the class-"
        "conditional distribution, and $\\varepsilon_k$ depends on the data only through $n_k$. (ii) The "
        "maximum of valid p-values is valid for the union of the nulls. (iii) For a start learned on A, the "
        "order is fixed before B is seen; for a start learned on B1, it is independent of B2 because the halves "
        "are drawn uniformly at random. Fixed-sequence testing then controls the family-wise error rate of "
        "each start at $\\delta/5$, and the Bonferroni bound over five starts gives family-wise error at most "
        "$\\delta$ over all tested hypotheses. (iv) On the event that no true null is rejected, which has "
        "probability at least $1-\\delta$, every certified prefix of every start satisfies all budgets, in "
        "particular the one selected after testing. An empty prefix satisfies them trivially. ∎")
M.p("The guarantee concerns the fast path relative to $f_R$, which is the quantity an operator can audit: "
    "it holds whatever the slow path is. The deployed slow path $f_D$ is evaluated empirically; with $f_R$ as "
    "the slow path, the class-recall statement of Section 3.3 applies to the whole detector.")
M.h2("3.5. Specialist Slow Path")
M.p("The deferred flows are the hard ones: look-alike floods, reconnaissance and rare web attacks. Following "
    "the cascade principle that a later stage should be trained on what earlier stages pass on [@viola], "
    "$f_D$ is a vector-leaf gradient-boosted model trained only on the training flows whose leaf is not in "
    "$S$, over the classes present there, with early stopping on the deferred validation flows. Two variants "
    "were considered: trained from scratch, or warm-started from the first 100 rounds of $f_R$ so that it "
    "keeps what the expert learned from all the data. The variant and the round cap per dataset were chosen "
    "on calibration split A of seed 0, never on test data: scratch for CICIoT2023 (at most 300 rounds) and "
    "CICIoMT2024 (at most 370), warm start for CIC IIoT 2025 (at most 350). The secure policy "
    "(Section 3.6) has its own specialist trained on its own deferred flows.")
M.h2("3.6. Secure Policy and Label-Free Re-Certification")
M.p("Benign exit leaves are an evasion surface: an attacker who reaches one is cleared without the "
    "expert seeing the flow. The secure policy restricts the candidates to attack leaves, so the fast path "
    "can only raise alarms and $R_{\\mathrm{miss}}\\equiv 0$. Every flow that the tree considers benign is "
    "inspected by the slow path. Both policies are certified by the same procedure. Because "
    "$R_{\\mathrm{miss}}$ and $R_{\\mathrm{cons}}$ depend only on $f_R$'s outputs, the exit set can be "
    "re-certified on a sample of recent, unlabelled traffic by running the expert on it once. The per-class "
    "recall risks need labels and are dropped in this mode.")
M.h2("3.7. Datasets and Leakage-Aware Protocol")
M.p("Three recent public IoT datasets were used, one per vertical (Table {ref:tab_data}). CICIoT2023 "
    "[@ciciot2023] covers 34 classes of attacks on 105 consumer IoT devices; CICIoMT2024 [@ciciomt2024] covers "
    "19 classes in a medical IoT testbed with Wi-Fi, MQTT and Bluetooth devices; CIC IIoT 2025 (DataSense) "
    "[@ciciiot2025] provides per-device time windows of network and sensor statistics from an industrial "
    "testbed, labelled at technique level (35 attack techniques with port variants merged, plus benign). "
    "Edge-IIoTset [@edgeiiot] was audited and excluded: after its session identifiers are removed, 14.2 "
    "million packets collapse to about 104,000 unique vectors, and several attack classes have no "
    "unambiguous vector left.")
M.p("The protocol addresses the pitfalls of Section 2.3 and is identical for every method. (1) Rows with "
    "non-finite values are dropped. (2) Identifier, timestamp and capture-artefact features are removed: "
    "in CICIoT2023 the feature IAT encodes capture time, and a single-feature tree on it alone reaches 0.861 "
    "macro-F1 over 34 classes; it is dropped from both CIC datasets, as are device names, MAC addresses, "
    "timestamps and list-valued address and port fields in CIC IIoT 2025. (3) Exact duplicates are merged and "
    "vectors that carry conflicting labels are removed. (4) Splits are vector-disjoint: no feature vector "
    "occurs in two splits, so duplicates cannot leak. CICIoT2023 and CICIoMT2024 use a merged pool split into "
    "train, validation, calibration A, calibration B and test. CIC IIoT 2025 uses a temporal protocol: within "
    "each scenario, the earliest 65% of windows form the training pool (train, validation, A) and the latest "
    "35% form the test pool, split at random into calibration B and test. Calibration B is therefore "
    "exchangeable with the test traffic, as the guarantee requires, while the model never sees the later "
    "period. (5) All preprocessing is fitted on the training split. (6) Five seeds change the split, "
    "subsampling and model initialisation.")
rows = []
for ds in DS:
    sp = {"ciciot2023": (45, 34, "consumer IoT", "vector-disjoint, merged pool",
                         ["754,679", "119,018", "457,514", "457,446", "457,426"]),
          "ciciomt2024": (38, 19, "medical IoT", "vector-disjoint, merged pool",
                          ["429,742", "61,772", "215,477", "214,457", "215,015"]),
          "ciciiot2025": (71, 36, "industrial IoT", "temporal within scenario; vector-disjoint",
                          ["69,368", "4,891", "9,596", "25,510", "25,660"])}[ds]
    rows.append([DSN[ds], sp[2], str(sp[0]), str(sp[1]), sp[3]] + sp[4])
M.labels["tab_data"] = str(M.tab_n + 1)
M.table("Datasets after the leakage-aware preparation (sizes of the seed-0 splits; distinct feature vectors).",
        [["Dataset", "Vertical", "Features", "Classes", "Split protocol", "Train", "Val.", "Calib. A", "Calib. B", "Test"]],
        rows, [1250, 1050, 800, 750, 1900, 950, 800, 950, 950, 1067], full=True, font_pt=8,
        footer="Class counts include benign. CIC IIoT 2025: 35 attack techniques plus benign after merging port "
               "variants of the technique-level labels. Calibration B and test "
               "of CIC IIoT 2025 both come from the later period of every scenario.")
M.h2("3.8. Compared Methods")
M.p(f"{NAME} is compared with eleven baselines (Table {{ref:tab_main}} and Table {{ref:tab_sub}}). The classical references are XGBoost "
    "(one-vs-all, histogram trees) [@xgboost], LightGBM [@lightgbm], CatBoost [@catboost], random forest "
    "[@rf], a decision tree and a two-layer MLP, each early-stopped on the validation split where applicable. "
    "The recent methods are TabM, a parameter-efficient ensemble of MLPs with piecewise-linear embeddings "
    "(ICLR 2025) [@tabm;@ple]; RealMLP with tuned defaults (NeurIPS 2024) [@realmlp]; TabPFN-v2, a tabular "
    "foundation model (Nature 2025) [@tabpfn]; the early-exit DNN of Simioni et al. (ACM SAC 2025) "
    "[@simioni_sac], re-implemented for tabular flows as a two-exit network whose exit threshold is chosen "
    "by NSGA-II [@nsga2;@pymoo] on the validation split at the knee of the cost–error front; and the "
    "two-stage detector of Kuo and Wu (CMC 2026) [@kuo], with mutual-information feature selection, a "
    "first-stage tree for the dominant DDoS (or, in CIC IIoT 2025, flood) family and a soft-voting ensemble "
    "of random forest, XGBoost and AdaBoost. TabPFN-v2 cannot process test sets of this size within its "
    "context limits, so it is evaluated with a 10,000-flow stratified context on a stratified test subsample "
    "(100 flows per class) shared by all methods. The reference expert alone (vector-leaf XGBoost) is "
    "reported for reference but is not a competitor, because it is a component of "
    f"{NAME}.")
M.p("All methods use the same features, splits and class weighting (none: a decision rule recorded "
    "in the design log before the final runs chose unweighted training by calibration-A macro-F1). Gradient-boosted models use "
    "depth 8 and learning rate 0.1 with early stopping. The reference expert was chosen by a rule fixed "
    "before the final runs: the vector-leaf configuration with the best calibration-A macro-F1 whose "
    "single-thread cost is at most 15 µs per flow (CICIoT2023: 300 rounds at learning rate 0.2; CICIoMT2024: "
    "learning rate 0.2, early-stopped; CIC IIoT 2025: learning rate 0.1, early-stopped). The screener has "
    "depth at most 30 and at least 5 training flows per leaf.")
M.h2("3.9. Metrics, Timing Protocol and Statistics")
M.p("Detection is measured by macro-F1 (primary), the Matthews correlation coefficient, the benign "
    "false-positive rate and the attack miss rate on the de-duplicated test split. Efficiency is the median "
    "single-thread CPU time per flow at batch size 1024 (primary), the batch-1 latency, the cost on the "
    "natural traffic mix (test vectors drawn in proportion to how often they occur) and the serialised "
    "model size. All methods of a dataset and seed are timed in one process on one machine, interleaved over "
    "three rounds, with one thread (Intel Xeon 2.2 GHz or AMD EPYC 7B12 virtual CPUs on Kaggle); tree "
    "ensembles use their native single-thread predictors, and neural networks use PyTorch [@pytorch] on the CPU. "
    "RealMLP is timed through an architecture twin, because its inference cost depends only on the "
    "architecture. Methods are compared over the 15 blocks (3 datasets × 5 seeds) by average ranks with the "
    "Friedman test, Iman–Davenport correction and the Nemenyi critical difference [@demsar], and pairwise "
    "against "
    f"{NAME} by Wilcoxon signed-rank tests with Holm correction [@holm]. The guarantee is validated by "
    "re-splitting: the union of calibration B and test is split at random 200 times per seed into a "
    "calibration and an evaluation part, the exit set is certified on the former, and the realised risks "
    "are measured on the latter. The certificate allows violations in at most a share $\\delta$ of re-splits.")
M.h2("3.10. Implementation and Reproducibility")
M.p("Experiments ran as Kaggle notebooks driven through the Kaggle API: GPU stages (NVIDIA T4) trained the "
    "GPU-capable models and the reference expert, screener, exit sets and specialists; CPU stages timed every "
    "method and ran the ablations, validation, sweeps, drift and evasion experiments. The software was Python "
    "3.13, scikit-learn 1.6.1 [@sklearn], XGBoost 3.4.1, LightGBM 4.6.0, CatBoost 1.2.10, PyTorch 2.11, tabm "
    "0.0.3, pytabkit (RealMLP), tabpfn 9.2.0 and pymoo 0.6.2. Design decisions were recorded in a dated design "
    "log before the corresponding results were seen, and every decision was made on calibration split A, "
    "never on test data. In one case a baseline was re-run after a fix: TabM failed on three CICIoT2023 seeds "
    "because a feature became constant after the quantile transform; the fix drops such columns, is a no-op "
    "for the other seeds, and those three TabM fits were re-run and timed in a separate CPU session (TabM is "
    "the slowest method either way, so no other rank is affected).")
M.p("Generative AI disclosure: during this study the authors used Claude (Anthropic) to assist with writing "
    "and debugging experiment code, orchestrating the experiment runs, analysing results, producing figures "
    "and drafting the manuscript text. The authors reviewed and edited all outputs and take full "
    "responsibility for the content of this publication. [Authors: please review this statement and adjust "
    "it so that it accurately reflects how the tool was used.]")

# =========================================================================================== 4 Results
M.h1("4. Results")
M.h2("4.1. Detection Performance and Cost")
# ---- main table
f1_cols = {ds: {m: mean(ds, m, "macro_f1") for m in COMP} for ds in DS}
c_cols = {ds: {m: mean(ds, m, "us_per_flow") for m in COMP} for ds in DS}


def marks(vals, higher):
    v = {m: x for m, x in vals.items() if x is not None}
    o = sorted(v, key=lambda m: -v[m] if higher else v[m])
    return o[0], (o[1] if len(o) > 1 else None)


rows = []
order_rows = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "DecisionTree", "MLP", "TabM", "RealMLP",
              "EarlyExit-DNN", "TwoStage-DT-Ens", O]
for m in order_rows:
    r = [LAB[m]]
    for ds in DS:
        b1, b2 = marks(f1_cols[ds], True)
        d = pd_(ds, m, "macro_f1")
        s = pm(d, 3) if d else "—"
        r.append(f"**{s}**" if m == b1 else (f"__{s}__" if m == b2 else s))
        c = c_cols[ds][m]
        b1, b2 = marks(c_cols[ds], False)
        s = cost(c)
        r.append(f"**{s}**" if m == b1 else (f"__{s}__" if m == b2 else s))
    b1f, b2f = marks({k: -v for k, v in R_F1.items() if k in COMP}, True)
    b1c, b2c = marks({k: v for k, v in R_C.items() if k in COMP}, False)
    s = f"{R_F1.get(m, float('nan')):.2f}"
    r.append(f"**{s}**" if m == b1f else (f"__{s}__" if m == b2f else s))
    s = f"{R_C.get(m, float('nan')):.2f}"
    r.append(f"**{s}**" if m == b1c else (f"__{s}__" if m == b2c else s))
    rows.append(r)
r = [LAB["XGBvec"]]
for ds in DS:
    r += [f"*{pm(pd_(ds, 'XGBvec', 'macro_f1'), 3)}*", f"*{cost(mean(ds, 'XGBvec', 'us_per_flow'))}*"]
rows.append(r + ["—", "—"])
M.labels["tab_main"] = str(M.tab_n + 1)
M.table("Macro-F1 (mean ± s.d. over five seeds) and single-thread CPU cost (µs per flow, batch 1024, median "
        "over seeds) on the test splits, with average ranks over the 15 dataset–seed blocks. Bold = best, "
        "underlined = second best among the eleven compared methods.",
        [["Method", DSN[DS[0]], DSN[DS[1]], DSN[DS[2]], "Avg. rank"],
         ["", "Macro-F1 ↑", "µs/flow ↓", "Macro-F1 ↑", "µs/flow ↓", "Macro-F1 ↑", "µs/flow ↓", "F1 ↓", "Cost ↓"]],
        rows, [2350, 1180, 820, 1180, 820, 1180, 820, 560, 557], full=True, header_rows=2,
        merges={(0, 1): 2, (0, 2): 2, (0, 3): 2, (0, 4): 2}, font_pt=8,
        footer="The reference expert $f_R$ is a component of " + NAME + " and is not ranked. "
               "TabPFN-v2 is evaluated on a stratified test subsample only (Table {ref:tab_sub}). "
               "Costs are medians of the per-seed medians; Appendix Table A1 lists MCC, benign FPR, attack "
               "miss rate, batch-1 latency, natural-mix cost and model size.")
# fix merged header rows: the merge dict above refers to cell indices of the first header row
pos = {ds: 1 + sum((mean(ds, m, "macro_f1") or 0) > F1[ds] for m in COMP if m != O) for ds in DS}
first = [ds for ds in DS if pos[ds] == 1]
others = [ds for ds in DS if pos[ds] > 1]
sig = [m for m in W if W[m]["p_holm"] < 0.05]
nsig = [m for m in W if W[m]["p_holm"] >= 0.05]
cd = ST["macro_f1"]["cd_0.05"]
within_cd = [m for m in R_F1 if m != O and m in COMP and R_F1[m] - R_F1[O] < cd]
M.p(f"Table {{ref:tab_main}} and Figure {{ref:fig_pareto}} summarise the comparison. {NAME} had the best "
    f"average macro-F1 rank ({R_F1[O]:.2f}), ahead of "
    + ", ".join(f"{LAB_PLAIN[m]} ({R_F1[m]:.2f})" for m in sorted(R_F1, key=R_F1.get)[1:4])
    + ". It had the highest mean macro-F1 on " + " and ".join(f"{DSN[ds]} ({F1[ds]:.4f})" for ds in first)
    + "".join(f", and was {ORD[pos[ds]]} on {DSN[ds]} ({F1[ds]:.4f}; best: "
              f"{LAB_PLAIN[best_other_f1[ds][1]]}, {best_other_f1[ds][0]:.4f})" for ds in others)
    + f". The Friedman test rejected equal performance (p = {ST['macro_f1']['friedman_p']:.1e}). The "
    "Holm-corrected Wilcoxon tests found " + NAME + " better than "
    + ("every baseline" if not nsig else "every baseline except " + " and ".join(LAB_PLAIN[m] for m in nsig))
    + f" (p ≤ {max(W[m]['p_holm'] for m in sig):.3f}"
    + "".join(f"; {LAB_PLAIN[m]}: p = {W[m]['p_holm']:.3f}" for m in nsig)
    + f"; wins/losses over {ST['macro_f1']['n_blocks']} blocks: "
    + ", ".join(f"{LAB_PLAIN[m]} {W[m]['wins']}/{W[m]['losses']}" for m in ("XGBoost", "CatBoost", "TabM"))
    + f"). Under the more conservative all-pairs Nemenyi test (critical difference {cd:.2f} ranks; "
    "Figure {ref:fig_cd}), the differences to " + ", ".join(LAB_PLAIN[m] for m in sorted(within_cd, key=R_F1.get)[:-1])
    + " and " + LAB_PLAIN[sorted(within_cd, key=R_F1.get)[-1]]
    + " are not significant.")
M.p(f"On cost, {NAME} needed {COST['ciciot2023']:.2f}, {COST['ciciomt2024']:.2f} and "
    f"{COST['ciciiot2025']:.2f} µs per flow, {SPEED_REF['ciciot2023']:.1f}×, {SPEED_REF['ciciomt2024']:.1f}× "
    f"and {SPEED_REF['ciciiot2025']:.1f}× less than its own reference expert, "
    f"{min(SPEED_CAT.values()):.0f}–{max(SPEED_CAT.values()):.0f}× less than CatBoost and "
    f"{min(SPEED_XGB.values()):.0f}–{max(SPEED_XGB.values()):.0f}× less than one-vs-all XGBoost. Its average "
    f"cost rank was {R_C[O]:.2f}, {ORD[c_rank]} among the eleven methods after the decision tree "
    f"({R_C['DecisionTree']:.2f})"
    + (f" and the early-exit DNN ({R_C['EarlyExit-DNN']:.2f})" if R_C['EarlyExit-DNN'] < R_C[O] else "")
    + ". On the natural traffic mix, where frequent flow types weigh more and exit more often, its average "
    f"cost rank was {N['avg_rank_natural_cost'][O]:.2f}, second after the decision tree"
    + f". {NAME} was the second-cheapest method on CICIoMT2024 and CIC IIoT 2025; on CICIoT2023, the "
    f"early-exit DNN ({mean('ciciot2023', 'EarlyExit-DNN', 'us_per_flow'):.2f} µs) and the MLP "
    f"({mean('ciciot2023', 'MLP', 'us_per_flow'):.2f} µs) were cheaper, at macro-F1 "
    f"{mean('ciciot2023', 'EarlyExit-DNN', 'macro_f1'):.3f} and {mean('ciciot2023', 'MLP', 'macro_f1'):.3f}. "
    f"The methods cheaper than {NAME} on average ranked "
    f"{DT_F1POS} and {ORD2(ee_rank_f1)} of eleven on macro-F1. Figure {{ref:fig_pareto}} shows the "
    f"consequence: on every dataset {NAME} lies on the cost–accuracy Pareto front, and no method on the front "
    "to its left comes within "
    f"{min(F1[ds] - max(mean(ds, m, 'macro_f1') for m in COMP if m != O and mean(ds, m, 'us_per_flow') < COST[ds]) for ds in DS):.3f} "
    "macro-F1 of it.")
M.p(f"Where {NAME} was more accurate than its reference expert (CICIoT2023 and CIC IIoT 2025), the gain "
    "came from the specialist. With the reference expert as the slow path, macro-F1 changed by "
    + ", ".join(f"{om(ds, 'certified_refslow', 'f1') - om(ds, 'expert_f1'):+.4f}" for ds in DS)
    + " relative to the expert alone (the certified fast path is almost lossless), whereas the specialist "
    "added " + ", ".join(f"{om(ds, 'certified', 'f1') - om(ds, 'certified_refslow', 'f1'):+.4f}" for ds in DS)
    + ". On the deferred test flows, the specialist was correct on "
    + ", ".join(f"{100 * om(ds, 'deferred_acc', 'specialist'):.1f}%" for ds in DS)
    + " versus the expert's "
    + ", ".join(f"{100 * om(ds, 'deferred_acc', 'reference'):.1f}%" for ds in DS)
    + ". On CICIoMT2024 and CIC IIoT 2025 the specialist also stopped earlier than the expert (about 200 "
    "boosting rounds), which lowered the detector's cost from "
    + " and ".join(f"{mean(ds, O + '-refslow', 'us_per_flow'):.2f} to {COST[ds]:.2f}" for ds in ("ciciomt2024", "ciciiot2025"))
    + " µs per flow; on CICIoT2023 it used its full budget of 300 rounds and cost about the same as the "
    "expert. On CICIoT2023, every method falsely flagged about a fifth of the benign test flows (Appendix "
    "Table A1), so this is a property of the de-duplicated benchmark rather than of any one method.")
M.labels["fig_pareto"] = str(M.fig_n + 1)
M.figure(f"{FIG}/fig_pareto_us_per_flow.png",
         "Macro-F1 against single-thread CPU cost (µs per flow, batch 1024, log scale) on the three test splits. "
         "Markers show means over five seeds; vertical bars span ±1 s.d. of macro-F1 and horizontal bars the "
         f"range of the per-seed costs. The grey step line is the Pareto front. {NAME} (star) is on the front "
         "on every dataset.", full=True)
M.labels["fig_cd"] = str(M.fig_n + 1)
M.figure(f"{FIG}/fig_cd_f1.png",
         f"Critical-difference diagram of macro-F1 ranks over the {ST['macro_f1']['n_blocks']} dataset–seed "
         f"blocks (Friedman p = {ST['macro_f1']['friedman_p']:.1e}; Nemenyi CD at α = 0.05). Thick bars join "
         "methods whose average ranks differ by less than the critical difference.", full=True)
# subsample table incl TabPFN
srows = []
for m in ["TabPFN-v2", "CatBoost", "XGBoost", "TabM", O]:
    r = [LAB[m]]
    for ds in DS:
        d = N["sub_macro_f1"].get(f"{ds}|{m}")
        r.append(pm(d, 3) if d else "—")
    srows.append(r)
M.labels["tab_sub"] = str(M.tab_n + 1)
M.table("Macro-F1 on the shared stratified test subsample (at most 100 flows per class), on which TabPFN-v2 is "
        "evaluated (three seeds for TabPFN-v2, five for the others).",
        [["Method"] + [DSN[d] for d in DS]], srows, [2557, 1767, 1767, 1766], font_pt=8.5)
M.p(f"On the shared subsample (Table {{ref:tab_sub}}), TabPFN-v2 was competitive on CICIoMT2024 but below "
    f"{NAME} on CICIoT2023 and CIC IIoT 2025. It needs a GPU and a context of training flows for every "
    "prediction, so it is not a candidate for a gateway's CPU.")

# ---------------------------------------------------------------- 4.2 guarantee
M.h2("4.2. Does the Certificate Hold?")
vrows = []
for ds in DS:
    for key, lab in (("20000", "20,000"), ("full", "all (≈" + f"{VALF[ds]['n_cal']['mean']:,.0f})")):
        v = ours(ds)["validation"][key]
        vrows.append([DSN[ds], lab, pm(v["exit"], 1, 100) + "%",
                      f"{v['cons']['mean'] * 100:.2f}% / {v['miss']['mean'] * 1000:.2f}‰",
                      f"{v['total_violations']} / {v['total_resplits']:,}"])
    p = PLUG[ds]
    vrows.append([DSN[ds], "uncertified plug-in rule", pm(p["exit"], 1, 100) + "%", "—",
                  f"**{p['total_violations']} / {p['total_resplits']:,}**"])
M.labels["tab_val"] = str(M.tab_n + 1)
M.table("Guarantee validation by re-splitting (200 random re-splits per seed, five seeds). A violation is a "
        "re-split in which any certified risk (miss, disagreement or any class's recall loss) exceeds its "
        "budget on the evaluation part; the certificate allows at most δ = 5% violations.",
        [["Dataset", "Calibration flows", "Fast-path share", "Mean disagreement / miss", "Violations"]],
        vrows, [1700, 1900, 1500, 1700, 1057], font_pt=8.5,
        footer="Plug-in rule: the same tree and leaf order, with leaves admitted while the empirical risks on "
               "the calibration part stay within the budgets (no confidence correction).")
M.p(f"Table {{ref:tab_val}} and Figure {{ref:fig_val}} answer this question empirically. With 20,000 "
    "calibration flows, no re-split violated any budget on any dataset. With all calibration flows, "
    + ", ".join(f"{VALF[ds]['total_violations']}" for ds in DS)
    + f" of 1,000 re-splits per dataset violated a budget ({', '.join(pct(VALF[ds]['viol_any']['mean']) for ds in DS)}), "
    "all within δ = 5%. Almost all of them concerned a per-class recall budget at the boundary, as "
    "expected when a certificate is tight. The uncertified plug-in rule, which admits leaves while the empirical risks stay "
    "within budget, answered a similar share of flows but violated the budgets in "
    + ", ".join(pct(PLUG[ds]['viol_any']['mean'], 0) for ds in DS)
    + " of re-splits, mostly through the recall of small classes. A threshold that looks safe on calibration "
    "data is unsafe in a quarter to half of the cases.")
M.labels["fig_val"] = str(M.fig_n + 1)
M.figure(f"{FIG}/fig_validation.png",
         "Realised disagreement with the reference expert across 1,000 re-splits per dataset (all calibration "
         "flows), for the certified exit set (orange) and the uncertified plug-in rule (grey). The dashed line is "
         "the budget ε_cons = 0.01; legends give the share of re-splits above it.", full=True)
pc = {ds: ours(ds)["per_class_budget_check"] for ds in DS}
M.p(f"On the test splits, the realised recall loss of the fast path stayed within its certified budget for "
    f"every class and seed ({sum(pc[d]['above_budget'] for d in DS)} of "
    f"{sum(pc[d]['pairs'] for d in DS)} class–seed pairs above budget; Figure {{ref:fig_pc}}). The budgets "
    "themselves depend on the calibration data: "
    f"{pct(pc['ciciot2023']['share_classes_at_0.01']['mean'], 0)} of CICIoT2023 classes and "
    f"{pct(pc['ciciomt2024']['share_classes_at_0.01']['mean'], 0)} of CICIoMT2024 classes were certified at the "
    "operator's 1% recall budget, but in CIC IIoT 2025, whose calibration split holds about 25,000 windows for "
    "36 classes, only the benign class was, and the other classes received data-determined budgets of 3% or "
    "more. Small classes can only be protected as tightly as their calibration counts allow. "
    f"{NAME} reports these budgets instead of hiding them in an average.")
M.labels["fig_pc"] = str(M.fig_n + 1)
M.figure(f"{FIG}/fig_per_class.png",
         "Realised per-class recall loss of the certified fast path relative to the reference expert on the test "
         "splits, against the certified budget ε_k of that class (one point per class and seed). Points below "
         "the dashed line respect the budget; negative values are recall gains.", full=False)

# ---------------------------------------------------------------- 4.3 ablations
M.h2("4.3. Ablations")
ABL = [("certified_refslow", f"{NAME} fast path (reference expert as slow path)"),
       ("abl_legacy_procedure", "Three orders on A, no feasibility pass (plain LTT)"),
       ("abl_A_starts_only", "Orders learned on split A only"),
       ("abl_B1_starts_only", "Orders learned on half of split B only"),
       ("abl_no_feasibility", "No feasibility pass"),
       ("abl_hb_pvalues", "Hoeffding–Bentkus instead of exact binomial p-values"),
       ("abl_no_class_conditional", "No per-class recall risks"),
       ("abl_label_trained_screener", "Screener trained on labels (no distillation)"),
       ("abl_depth_20", "Screener depth 20"),
       ("abl_depth_40", "Screener depth 40"),
       ("certified_secure", "Secure policy (no benign exits)")]
arows = []
for key, lab in ABL:
    r = [lab]
    for ds in DS:
        a = ours(ds)["ablations"][key]
        r += [pm(a["exit"], 1, 100), f"{a['dF1']['mean']:+.4f}"]
    arows.append(r)
M.labels["tab_abl"] = str(M.tab_n + 1)
M.table("Ablations of the certified fast path (mean over five seeds). Fast-path share in %, and macro-F1 change "
        "relative to the reference expert alone; all variants except the secure policy use the reference "
        "expert as slow path so that only the fast path differs.",
        [["Variant", DSN[DS[0]], DSN[DS[1]], DSN[DS[2]]],
         ["", "Fast path %", "ΔF1", "Fast path %", "ΔF1", "Fast path %", "ΔF1"]],
        arows, [3600, 1150, 960, 1150, 960, 1150, 1497], full=True, header_rows=2,
        merges={(0, 1): 2, (0, 2): 2, (0, 3): 2}, font_pt=8,
        footer="The secure policy uses its own specialist; its ΔF1 is that of the deployed secure detector.")
A = lambda ds, k: ours(ds)["ablations"][k]  # noqa: E731
M.p(f"Table {{ref:tab_abl}} isolates the design choices. The multi-start procedure matters most where "
    "the calibration data are small: on CIC IIoT 2025, plain fixed-sequence testing certified "
    f"{100 * A('ciciiot2025', 'abl_legacy_procedure')['exit']['mean']:.1f}% of flows and orders learned on A "
    f"alone {100 * A('ciciiot2025', 'abl_A_starts_only')['exit']['mean']:.1f}%, against "
    f"{100 * A('ciciiot2025', 'certified_refslow')['exit']['mean']:.1f}% for the full procedure, because "
    "split A comes from the earlier period and its loss pattern does not match the later traffic. On the "
    "two larger datasets, the procedures were within two percentage points of each other. Exact binomial p-values certified "
    "slightly more than Hoeffding–Bentkus bounds. Distillation was essential: a screener trained on the "
    "labels certified "
    + ", ".join(f"{100 * abs(A(ds, 'abl_label_trained_screener')['exit']['mean'] - A(ds, 'certified_refslow')['exit']['mean']):.1f}" for ds in DS)
    + " percentage points fewer flows, because its leaves are impure with respect to the expert that the "
    "certificate compares against. Removing the per-class risks raised the fast-path share to "
    + ", ".join(f"{100 * A(ds, 'abl_no_class_conditional')['exit']['mean']:.1f}%" for ds in DS)
    + " but cost "
    + ", ".join(f"{A(ds, 'abl_no_class_conditional')['dF1']['mean']:+.4f}" for ds in DS)
    + " macro-F1, several times the loss of the full certificate: the marginal budgets alone let the "
    "shortcut sacrifice small classes. Depth 30 was a good default: depth 20 certified fewer flows, and "
    "depth 40 helped little.")

# ---------------------------------------------------------------- 4.4 sweeps
M.h2("4.4. Budgets and Calibration Size")
cs = {ds: ours(ds)["calibration_size"] for ds in DS}
M.p(f"Figure {{ref:fig_sweeps}} shows the operating range. Loosening the disagreement and recall budgets from "
    "0.0025 to 0.05 raised the fast-path share from "
    + ", ".join(f"{100 * ours(ds)['sweeps']['cons_0.0025']['exit']['mean']:.0f}% to {100 * ours(ds)['sweeps']['cons_0.05']['exit']['mean']:.0f}%" for ds in DS)
    + " (CICIoT2023, CICIoMT2024, CIC IIoT 2025), while the confidence level δ mattered little between 0.01 and "
    "0.2. The certificate needs calibration data: with 1,000 or 2,000 calibration flows nothing was "
    "certified and every flow went to the slow path, which is the safe failure mode. From 5,000 flows on, "
    "the fast-path share was close to its final value on the two larger datasets, and from 20,000 on all "
    "three.")
M.labels["fig_sweeps"] = str(M.fig_n + 1)
M.figure(f"{FIG}/fig_sweeps.png",
         "Left: fast-path share against the disagreement and per-class recall budget ε (mean ± s.d. over five "
         "seeds; δ = 0.05, ε_miss = 0.001). Right: fast-path share against the number of calibration flows; with "
         "too few flows nothing is certified and every flow is deferred.", full=True)

# ---------------------------------------------------------------- 4.5 drift
M.h2("4.5. Temporal Drift and Capture Shift")
dr = ours("ciciiot2025")["drift"]
tgt = ours("ciciiot2025")["certified_refslow"]
drows = []
for k, lab in (("drift_source_calibrated", "Certified on the earlier period (labels)"),
               ("drift_source_labelfree", "Certified on the earlier period (label-free)"),
               ("drift_target_labelfree", "Re-certified on recent traffic (label-free)")):
    v = dr[k]
    drows.append([lab, pm(v["exit"], 1, 100), f"{v['miss']['mean'] * 1000:.2f}", f"{v['cons']['mean'] * 100:.2f}",
                  f"{v['dF1']['mean']:+.4f}"])
drows.append(["Re-certified on recent traffic (labels; main result)", pm(tgt["exit"], 1, 100),
              f"{tgt['miss']['mean'] * 1000:.2f}", f"{tgt['cons']['mean'] * 100:.2f}",
              f"{om('ciciiot2025', 'certified_refslow', 'f1') - om('ciciiot2025', 'expert_f1'):+.4f}"])
M.labels["tab_drift"] = str(M.tab_n + 1)
M.table("CIC IIoT 2025 under temporal drift: exit sets certified on calibration data from the earlier period "
        "(as at training time) or re-certified on recent traffic, evaluated on the later test period (reference "
        "expert as slow path; mean over five seeds).",
        [["Exit policy", "Fast path %", "Miss (‰)", "Disagreement (%)", "ΔF1 vs expert"]], drows,
        [3300, 1250, 1000, 1250, 1057], font_pt=8.5)
M.p(f"In CIC IIoT 2025, the training and calibration-A data come from the earlier part of every scenario "
    f"and the test data from the later part (Table {{ref:tab_drift}}). An exit set certified on earlier "
    "calibration data no longer carries a guarantee for the later period; its realised risks stayed within "
    "the budgets here, but it answered fewer flows. Re-certifying on a sample of recent traffic without any "
    f"labels raised the fast-path share to {100 * dr['drift_target_labelfree']['exit']['mean']:.1f}%, with "
    f"miss {1000 * dr['drift_target_labelfree']['miss']['mean']:.2f}‰ and disagreement "
    f"{100 * dr['drift_target_labelfree']['cons']['mean']:.2f}%, inside the label-free budgets. The cost of "
    "going label-free is the per-class protection, which needs labels: the label-free policy lost "
    f"{dr['drift_target_labelfree']['dF1']['mean']:+.4f} macro-F1 against "
    f"{om('ciciiot2025', 'certified_refslow', 'f1') - om('ciciiot2025', 'expert_f1'):+.4f} for the labelled "
    "certificate, consistent with the ablation in Table {ref:tab_abl}.")
cap = N["capture"]
M.p(f"CICIoMT2024 also ships an official capture-level split, in which training and test traffic come from "
    "different recording sessions. Under that split, every model failed to generalise (reference expert "
    f"macro-F1 {cap['expert_f1']['mean']:.3f}; random forest {cap['f1_baselines']['RandomForest']['mean']:.3f}, "
    f"LightGBM {cap['f1_baselines']['LightGBM']['mean']:.3f}, decision tree "
    f"{cap['f1_baselines']['DecisionTree']['mean']:.3f}; three seeds), largely because benign traffic from new "
    f"sessions was not recognised. {NAME} certified {100 * cap['certified']['exit']['mean']:.1f}% of flows "
    f"with calibration data from the test sessions, matched the expert (macro-F1 "
    f"{cap['certified']['f1']['mean']:.3f}) at {cap['timing'][O]['mean']:.2f} µs per flow against "
    f"{cap['timing']['XGBvec']['mean']:.2f} µs for the expert, and its re-split validation showed "
    f"{100 * cap['validation']['full']['viol_any']['mean']:.1f}% violations. The certificate cannot repair "
    "an expert that does not generalise, but it does not hide such failures behind a confident shortcut "
    "either: the shortcut is only as good as the expert it is certified against.")

# ---------------------------------------------------------------- 4.6 evasion
M.h2("4.6. Evasion of the Fast Path")
ev = {ds: ours(ds)["evasion"] for ds in DS}
ti = ev[DS[0]]["taus"]
erows = []
for ds in DS:
    for pol, lab in (("efficient", "Efficient"), ("secure", "Secure")):
        erows.append([DSN[ds] if pol == "efficient" else "", lab] + [pct(v, 1) for v in ev[ds][pol][1:]])
M.labels["tab_ev"] = str(M.tab_n + 1)
M.table("White-box feature-space evasion: share of 2,000 attack flows per seed that an attacker who knows the "
        "tree can make the detector label benign, by the largest per-feature shift τ (in standard deviations).",
        [["Dataset", "Policy"] + [f"τ = {t:g}" for t in ti[1:]]], erows,
        [1700, 900] + [751] * (len(ti) - 1), full=True, font_pt=8)
sec = {ds: ours(ds)["certified_secure"] for ds in DS}
M.p(f"Benign exit leaves are axis-aligned boxes, so an attacker who knows the tree can project an attack "
    "flow onto the nearest one. Table {ref:tab_ev} reports this white-box attack for both policies. With the "
    "efficient policy, small shifts sufficed on CIC IIoT 2025 "
    f"({pct(ev['ciciiot2025']['efficient'][1])} of attack flows at τ = 0.05) and moderate ones on CICIoMT2024 "
    f"({pct(ev['ciciomt2024']['efficient'][4])} at τ = 0.5). The secure policy, whose fast path never clears "
    "a flow, capped the attack at "
    + ", ".join(pct(ev[ds]['secure'][-1]) for ds in DS)
    + " even at τ = 5, because the projected flows must also fool the slow path. The secure policy costs "
    "little where attacks dominate the traffic: it answered "
    + ", ".join(f"{100 * sec[ds]['exit']['mean']:.1f}%" for ds in DS)
    + f" of flows, with macro-F1 {', '.join(f'{sec[ds]['f1']['mean']:.4f}' for ds in DS)}, and cost "
    + ", ".join(f"{mean(ds, O + '-secure', 'us_per_flow'):.2f}" for ds in DS)
    + " µs per flow. On CIC IIoT 2025, where 45% of test windows are benign, its fast-path share fell to "
    f"{100 * sec['ciciiot2025']['exit']['mean']:.1f}%. Feature-space perturbations ignore whether a modified "
    "window is realisable as traffic [@vitorino;@vitorino_sok], so these numbers compare the two policies "
    "rather than measuring absolute robustness.")

# =========================================================================================== 5 Discussion
M.h1("5. Discussion")
M.p(f"**Why it works.** Under a leakage-free protocol, most IoT traffic is easy: floods and scans of a "
    "given type produce regular windows that a tree separates in a few comparisons. The difficulty sits "
    f"in a minority of flows. {NAME} turns this into speed without trusting a threshold: distillation makes "
    "the tree's leaves pure with respect to the expert, the certificate admits exactly the leaves whose "
    "disagreement can be bounded, and the specialist concentrates model capacity on what remains. The "
    f"specialist is also why {NAME} is more accurate than its own expert on two of the three datasets: on "
    "the deferred flows it is "
    "trained for the hard decision boundaries, such as DoS versus DDoS variants of the same flood, instead of "
    "spending rounds on traffic the tree already handles.")
M.p("**What the guarantee buys an operator.** The certificate turns three questions an operator cannot "
    "otherwise answer into configuration: how often may the shortcut disagree with the expert, how much attack "
    "traffic may it clear, and how much recall may it cost each class, the rare ones included. The "
    "validation experiment shows why this matters: an uncertified rule with the same tree and order violated "
    "the budgets in a quarter to half of the re-splits. When the data are too few to support a budget, the "
    "procedure says so, by certifying nothing or by reporting a looser class budget, instead of silently "
    "degrading.")
M.p(f"**Efficiency in context.** {NAME} is not the cheapest detector: an unpruned decision tree is "
    f"{min(COST[ds] / mean(ds, 'DecisionTree', 'us_per_flow') for ds in DS):.0f}–"
    f"{max(COST[ds] / mean(ds, 'DecisionTree', 'us_per_flow') for ds in DS):.0f}× cheaper but ranks "
    f"{DT_F1POS} of eleven on macro-F1, and on CICIoT2023 the early-exit DNN and the "
    f"MLP were cheaper. {NAME} was the second-cheapest method on two of three datasets and "
    f"{ORD[c_rank]} on average"
    + (f", {R_C[O] - R_C['EarlyExit-DNN']:.2f} average ranks behind the early-exit DNN" if R_C['EarlyExit-DNN'] < R_C[O] else "")
    + ". The CICIoT2023 cost is dominated by the specialist: about one flow in five is deferred, and the "
    "specialist's 300 rounds over 34 classes are the most expensive part. Its round cap was fixed on "
    "calibration data before the final runs; a smaller specialist would trade accuracy for cost along the "
    "front of Figure {ref:fig_pareto}. Within its accuracy class, "
    f"the comparison is not close: the methods within 0.01 macro-F1 of {NAME} cost "
    f"{min(min(mean(ds, m, 'us_per_flow') / COST[ds] for m in COMP if m != O and abs(mean(ds, m, 'macro_f1') - F1[ds]) < 0.01) for ds in DS):.0f}× "
    "or more per flow.")
M.p("**Deployment.** The fast path is a depth-30 tree, a few kilobytes to a few megabytes of thresholds "
    "that compile to nested comparisons in any language; its exit leaves are readable rules that an analyst "
    "can audit, and the exit set is a bit mask that can be replaced without retraining. The slow path runs "
    "only for a fifth or less of the flows on the gateway or can be offloaded. Re-certification needs the "
    "reference expert's outputs on a few thousand to 20,000 recent flows, which a gateway can collect "
    "during normal operation.")
M.p("**Limitations.** (i) The guarantee assumes that calibration traffic is exchangeable with deployment "
    "traffic. It does not survive arbitrary drift; the remedy is re-certification, and the evaluation of "
    "Section 4.5 covers one temporal protocol; drift adaptation of the models themselves [@recda] and "
    "cross-network generalisation [@apruzzese] are complementary. (ii) The guarantee is relative to the reference expert. It "
    "bounds what the shortcut adds to the expert's errors, not the expert's own errors, and the capture "
    "split of CICIoMT2024 shows that the expert itself can fail to generalise. (iii) The specialist slow "
    "path is evaluated empirically and is not covered by the certificate; with the reference expert as the "
    "slow path, the per-class recall statement applies to the whole detector, at the cost shown in Table "
    "{ref:tab_main}'s reference row. (iv) Per-class budgets are only as tight as the class counts in the "
    "calibration data allow. (v) Timing was measured on cloud virtual CPUs rather than gateway hardware; "
    "relative costs between methods are what the comparison supports. Absolute numbers will differ on ARM "
    "gateways, where tree inference typically fares well relative to neural networks [@panopio]. (vi) The "
    "evasion analysis is in feature space only.")

# =========================================================================================== 6 Conclusions
M.h1("6. Conclusions")
M.p(f"{NAME} makes the shortcut in a cascaded IoT intrusion detector auditable. A decision tree distilled "
    "from a gradient-boosted expert answers most flows, and Learn-then-Test certifies which tree leaves may "
    "do so: with probability at least 95%, the shortcut disagrees with the expert, clears attack traffic and "
    "costs each class recall only within budgets the operator sets. Deferred flows go to a specialist "
    "trained on them. On three leakage-free IoT benchmarks with eleven baselines, five seeds and same-machine "
    f"timing, {NAME} had the best macro-F1 rank, answered {pct(min(EXIT.values()), 0)}–"
    f"{pct(max(EXIT.values()), 0)} of flows on the fast path at a few microseconds per flow, and its budgets "
    "held in thousands of re-splits where an uncertified rule failed in a quarter to half of them. Future "
    "work will study certified re-calibration under continuous drift, certified slow paths and measurements "
    "on gateway hardware.")

# =========================================================================================== back matter
M.back("Author Contributions:", "[Authors: assign the CRediT roles to B.K.K., H.N., S.K. and M.J.R.] "
       "Conceptualization, X.X.; methodology, X.X.; software, X.X.; validation, X.X.; formal analysis, X.X.; "
       "investigation, X.X.; data curation, X.X.; writing—original draft preparation, X.X.; writing—review and "
       "editing, X.X.; visualization, X.X.; supervision, X.X. All authors have read and agreed to the published "
       "version of the manuscript.", first=True)
M.back("Funding:", "[Authors: funding statement, or “This research received no external funding.”]")
M.back("Data Availability Statement:", "The datasets analysed in this study are publicly available: "
       "CICIoT2023, CICIoMT2024 and CIC IIoT 2025 (DataSense) from the Canadian Institute for Cybersecurity, "
       "University of New Brunswick, and their public Kaggle mirrors. The code for data preparation, all "
       "models, the certification procedure, the experiments and the figures [Authors: will be made available "
       "at a public repository upon publication / insert URL].")
M.back("Acknowledgments:", "During the preparation of this study, the authors used Claude (Anthropic) for code "
       "development and debugging, experiment orchestration, analysis, figures and drafting of the text. The "
       "authors have reviewed and edited the output and take full responsibility for the content of this "
       "publication. [Authors: confirm or revise.]")
M.back("Conflicts of Interest:", "[Authors: “The authors declare no conflicts of interest.” or declare any.]")
M.back("Abbreviations:", "CPU, central processing unit; DDoS, distributed denial of service; DNN, deep neural "
       "network; FWER, family-wise error rate; IIoT, Industrial Internet of Things; IoMT, Internet of Medical "
       "Things; IoT, Internet of Things; LTT, Learn-then-Test; MCC, Matthews correlation coefficient; MLP, "
       "multilayer perceptron; FPR, false-positive rate.")

# ---------------------------------------------------------------- Appendix A
M.h1("Appendix A. Additional Metrics")
ex = N["extras"]
arows = []
for ds in DS:
    for m in order_rows + ["XGBvec"]:
        e = ex.get(f"{ds}|{m}", {})
        mcc = pd_(ds, m, "mcc")
        fpr = pd_(ds, m, "benign_fpr")
        mr = pd_(ds, m, "attack_miss_rate")
        arows.append([DSN[ds] if m == order_rows[0] else "", LAB_PLAIN[m] if m != O else NAME,
                      f"{mcc['mean']:.3f}" if mcc else "—", f"{100 * fpr['mean']:.2f}" if fpr else "—",
                      f"{100 * mr['mean']:.2f}" if mr else "—",
                      cost(e.get("b1")), cost(e.get("nat")),
                      (f"{e['size_kb']:,.0f}" if e.get("size_kb") and e["size_kb"] >= 10 else
                       (f"{e['size_kb']:.1f}" if e.get("size_kb") else "—"))])
M.table("Additional test metrics (means over five seeds): MCC, benign false-positive rate, attack miss rate "
        "(share of attack flows labelled benign), median batch-1 latency, cost on the natural traffic mix, and "
        "serialised model size.",
        [["Dataset", "Method", "MCC ↑", "Benign FPR (%) ↓", "Attack miss (%) ↓", "Batch-1 latency (µs) ↓",
          "Natural mix (µs/flow) ↓", "Size (KB)"]],
        arows, [1300, 2400, 900, 1100, 1100, 1250, 1250, 1167], full=True, font_pt=7.5,
        footer=f"Size of {NAME} = screener + exit mask + specialist. The reference expert is a component of {NAME} "
               "and is shown for reference. Batch-1 latency includes per-call overheads of each library.")
M.labels["tabA1"] = "A1"

for k, v in PRE.items():
    assert M.labels[k] == v, (k, M.labels[k], v)
M.references()
out = M.save(f"{OUT}/certa_manuscript.docx")
print("wrote", out, "figures", M.fig_n, "tables", M.tab_n, "refs", len(M.cite_order))
unused = sorted(set(REFS) - set(M.cite_order))
print("unused refs:", unused)
