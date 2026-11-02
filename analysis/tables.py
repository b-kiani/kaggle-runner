"""Paper tables (as builder markup rows) from the aggregated rows and the per-seed ours.json files.

Every function returns (header_rows, body_rows, notes) ready for docx_builder.Manuscript.table().
Numbers are mean ± sample s.d. over seeds; best value bold, second best underlined (per dataset column).
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from aggregate import DATASETS, OURS

ORDER = ["XGBoost", "LightGBM", "CatBoost", "XGBvec", "RandomForest", "DecisionTree", "MLP", "TabPFN-v2", "TabM", "RealMLP",
         "EarlyExit-DNN", "TwoStage-DT-Ens", OURS, OURS + "-secure", OURS + "-refslow"]
LABEL = {"XGBoost": "XGBoost", "LightGBM": "LightGBM", "CatBoost": "CatBoost",
         "XGBvec": "Reference expert alone (vector-leaf XGBoost)",
         "RandomForest": "Random forest", "DecisionTree": "Decision tree", "MLP": "MLP", "TabPFN-v2": "TabPFN-v2 †",
         "TabM": "TabM", "RealMLP": "RealMLP", "EarlyExit-DNN": "Early-exit DNN", "TwoStage-DT-Ens": "Two-stage DT→ens.",
         OURS: "Ours", OURS + "-secure": "Ours (secure policy)", OURS + "-refslow": "Ours, reference slow path"}


def pm(mean, sd, nd=3):
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return "—"
    if sd is None or np.isnan(sd):
        return f"{mean:.{nd}f}"
    return f"{mean:.{nd}f} ± {sd:.{nd}f}"


def fmt_cost(v):
    if v is None or np.isnan(v):
        return "—"
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def rank_marks(values, higher_better=True):
    """index -> markup wrapper ('**', '__' or '') for best and second best."""
    s = pd.Series(values).dropna()
    if s.empty:
        return {}
    order = s.sort_values(ascending=not higher_better).index.tolist()
    marks = {}
    if order:
        marks[order[0]] = "**"
    if len(order) > 1:
        marks[order[1]] = "__"
    return marks


def main_table(df, ds, ours_name="Ours", cost_col="us_per_flow", use_sub_for=("TabPFN-v2",)):
    g = df[df["dataset"] == ds]
    methods = [m for m in ORDER if m in g["method"].unique()]
    stats = {}
    for m in methods:
        gm = g[g["method"] == m]
        f1c = "sub_macro_f1" if m in use_sub_for else "macro_f1"
        stats[m] = {
            "f1": (gm[f1c].mean(), gm[f1c].std(ddof=1)),
            "mcc": (gm["mcc"].mean() if "mcc" in gm and gm["mcc"].notna().any() else np.nan,
                    gm["mcc"].std(ddof=1) if "mcc" in gm else np.nan),
            "fpr": gm["benign_fpr"].mean() if "benign_fpr" in gm else np.nan,
            "miss": gm["attack_miss_rate"].mean() if "attack_miss_rate" in gm else np.nan,
            "cost": gm[cost_col].median() if cost_col in gm and gm[cost_col].notna().any() else np.nan,
            "b1": gm["latency_b1_us"].median() if "latency_b1_us" in gm and gm["latency_b1_us"].notna().any() else np.nan,
            "size": gm["size_bytes"].median() / 1e6 if "size_bytes" in gm and gm["size_bytes"].notna().any() else np.nan,
        }
    comparable = [m for m in methods if m not in use_sub_for and m not in (OURS + "-secure", OURS + "-refslow", "XGBvec")]
    f1_marks = rank_marks({m: stats[m]["f1"][0] for m in comparable}, True)
    cost_marks = rank_marks({m: stats[m]["cost"] for m in comparable}, False)
    header = [["Method", "Macro-F1 ↑", "MCC ↑", "Benign FPR ↓", "Attack miss ↓",
               "CPU µs/flow ↓", "Latency b=1 (µs) ↓", "Size (MB) ↓"]]
    rows = []
    for m in methods:
        st = stats[m]
        f1 = pm(*st["f1"])
        c = fmt_cost(st["cost"])
        mk = f1_marks.get(m, "")
        if mk:
            f1 = f"{mk}{f1}{mk}"
        mk = cost_marks.get(m, "")
        if mk and c != "—":
            c = f"{mk}{c}{mk}"
        name = LABEL.get(m, m).replace("Ours", ours_name)
        rows.append([name, f1, pm(*st["mcc"]), f"{st['fpr']:.3f}" if not np.isnan(st["fpr"]) else "—",
                     f"{st['miss']:.3f}" if not np.isnan(st["miss"]) else "—", c,
                     fmt_cost(st["b1"]), f"{st['size']:.2f}" if not np.isnan(st["size"]) else "—"])
    return header, rows


def load_ours(root, ds, suffix=""):
    out = []
    for f in sorted(glob.glob(os.path.join(root, f"c-{ds}{suffix}-s*", "run", "kaggle_output", ds, "seed*", "ours.json"))):
        d = json.load(open(f))
        k = next(iter(d))
        if "error" not in d[k]:
            out.append(d[k])
    return out


ABL = [("certified", "Full method (deployed: certified fast path + specialist slow path)"),
       ("certified_refslow", "Same exit set, reference expert as slow path (no specialist)"),
       ("abl_legacy_procedure", "Exit set: three leaf orders on split A, no feasibility pass (Amendment 1)"),
       ("abl_A_starts_only", "Exit set: orders learned on split A only"),
       ("abl_B1_starts_only", "Exit set: orders learned on half of split B only"),
       ("abl_no_feasibility", "Exit set: no feasibility pass"),
       ("abl_hb_pvalues", "Hoeffding-Bentkus p-values instead of exact binomial"),
       ("abl_no_class_conditional", "Without per-class recall risks (label-free certification)"),
       ("abl_label_trained_screener", "Screener trained on labels instead of distilled from the reference"),
       ("certified_secure", "Secure policy (benign leaves never exit; its own specialist)")]


def ablation_table(root, datasets, suffix=""):
    header = [["Variant"] + [DATASETS[d] for d in datasets for _ in (0, 1)],
              [""] + [x for _ in datasets for x in ("Fast path %", "Δ macro-F1")]]
    rows = []
    runs = {d: load_ours(root, d, suffix) for d in datasets}
    for key, label in ABL:
        row = [label]
        for d in datasets:
            ex, df1 = [], []
            for r in runs[d]:
                v = r["variants"].get(key)
                if v and "exit_rate" in v:
                    ex.append(100 * v["exit_rate"])
                    df1.append(v["report"]["macro_f1"] - r["expert_report"]["macro_f1"])
            row += [pm(np.mean(ex), np.std(ex, ddof=1) if len(ex) > 1 else np.nan, 1) if ex else "—",
                    f"{np.mean(df1):+.4f}" if df1 else "—"]
        rows.append(row)
    # depth sweep
    depths = sorted({int(k.split("_")[-1]) for d in datasets for r in runs[d] for k in r["variants"] if k.startswith("abl_depth_")}
                    | {r["depth"] for d in datasets for r in runs[d]})
    for D in depths:
        row = [f"Screener depth {D}"]
        for d in datasets:
            ex, df1 = [], []
            for r in runs[d]:
                v = r["variants"]["certified_refslow"] if r["depth"] == D else r["variants"].get(f"abl_depth_{D}")
                if v:
                    ex.append(100 * v["exit_rate"])
                    df1.append(v["report"]["macro_f1"] - r["expert_report"]["macro_f1"])
            row += [pm(np.mean(ex), np.std(ex, ddof=1) if len(ex) > 1 else np.nan, 1) if ex else "—",
                    f"{np.mean(df1):+.4f}" if df1 else "—"]
        rows.append(row)
    return header, rows


def validation_table(root, datasets, suffix=""):
    header = [["Dataset", "n (calibration)", "Fast path % (certified)", "Violations: any (cons, recall)",
               "Fast path % (plug-in)", "Violations plug-in"]]
    rows = []
    for d in datasets:
        runs = load_ours(root, d, suffix)
        if not runs:
            continue
        for nkey in sorted({k for r in runs for k in r["validation"]}, key=lambda k: int(k)):
            v = [r["validation"][nkey] for r in runs if nkey in r["validation"]]
            row = [DATASETS[d], f"{int(nkey):,}",
                   pm(100 * np.mean([x["exit_rate"] for x in v]), 100 * np.std([x["exit_rate"] for x in v]), 1),
                   f"{100 * np.mean([x['viol_any'] for x in v]):.1f}% ({100 * np.mean([x['viol_cons'] for x in v]):.1f}%, "
                   f"{100 * np.mean([x['viol_recall'] for x in v]):.1f}%)"]
            if nkey == max(runs[0]["validation"], key=int):
                pv = [r["validation_plugin"] for r in runs]
                row += [pm(100 * np.mean([x["exit_rate"] for x in pv]), 100 * np.std([x["exit_rate"] for x in pv]), 1),
                        f"{100 * np.mean([x['viol_any'] for x in pv]):.1f}%"]
            else:
                row += ["—", "—"]
            rows.append(row)
    return header, rows


def drift_table(root, ds, suffix=""):
    runs = load_ours(root, ds, suffix)
    keys = [("drift_source_calibrated", "Certified on the earlier period (labels)"),
            ("drift_source_labelfree", "Certified on the earlier period (label-free)"),
            ("drift_target_labelfree", "Re-certified on recent traffic (label-free)"),
            ("certified_refslow", "Re-certified on recent traffic (labels)")]
    header = [["Policy", "Fast path %", "Miss (x10^-3)", "Disagreement (%)", "Largest per-class recall loss",
               "Macro-F1"]]
    rows = []
    for k, lab in keys:
        vs = [r["variants"][k] for r in runs if k in r["variants"]]
        if not vs:
            continue
        rows.append([lab, pm(100 * np.mean([v["exit_rate"] for v in vs]), 100 * np.std([v["exit_rate"] for v in vs]), 1),
                     f"{1000 * np.mean([v['realised']['miss'] for v in vs]):.2f}",
                     f"{100 * np.mean([v['realised']['cons'] for v in vs]):.2f}",
                     f"{np.mean([max(v['per_class_recall_loss'].values()) for v in vs]):.4f}",
                     pm(np.mean([v["report"]["macro_f1"] for v in vs]), np.std([v["report"]["macro_f1"] for v in vs]))])
    return header, rows


def worst_recall_loss(expert_rep, cascade_rep):
    """Largest drop in per-class recall from the expert to the cascade (any class, benign included)."""
    e, c = expert_rep["per_class"], cascade_rep["per_class"]
    return max(e[k]["recall"] - c[k]["recall"] for k in e if k in c)
