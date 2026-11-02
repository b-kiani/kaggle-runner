"""Every number quoted in the manuscript, computed from the final results (single source of truth).

Run from the repo root:  python3 paper/numbers.py  ->  paper/numbers.json (+ a readable summary on stdout)
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from aggregate import DATASETS, OURS  # noqa: E402
import stats as ST  # noqa: E402

ROOT = ".results/results"
DSS = list(DATASETS)


def ms(v):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v),
            "min": float(np.min(v)), "max": float(np.max(v))} if v else None


def load_ours(ds, pat="-s*"):
    out = []
    for f in sorted(glob.glob(f"{ROOT}/c-{ds}{pat}/run/kaggle_output/{ds}/seed*/ours.json")):
        d = json.load(open(f))
        k = next(iter(d))
        if "error" not in d[k]:
            out.append(d[k])
    return out


def main():
    N = {}
    df = pd.read_csv("analysis/out/rows.csv")
    summ = json.load(open("analysis/out/summary.json"))
    N["summary"] = {k: summ[k] for k in summ if k != "per_dataset"}
    N["per_dataset"] = summ["per_dataset"]
    # ------------------------------------------------------------- statistics over 15 blocks
    excl = {OURS + "-secure", OURS + "-refslow", "XGBvec", "TabPFN-v2"}
    methods = [m for m in df["method"].unique() if m not in excl]
    N["stats"] = {}
    for metric, hib in (("macro_f1", True), ("us_per_flow", False), ("mcc", True)):
        M = ST.matrix(df, metric, methods)
        r = ST.friedman_nemenyi(M, higher_is_better=hib)
        r["wilcoxon_vs_ours"] = ST.wilcoxon_vs(M, OURS, higher_is_better=hib)
        N["stats"][metric] = r
    # TabPFN-v2 on the shared stratified subsample (sub_macro_f1)
    sub = df[df["sub_macro_f1"].notna()].groupby(["dataset", "method"])["sub_macro_f1"].agg(["mean", "std", "count"])
    N["sub_macro_f1"] = {f"{d}|{m}": {"mean": float(r["mean"]), "sd": float(r["std"]) if r["count"] > 1 else 0.0,
                                      "n": int(r["count"])} for (d, m), r in sub.iterrows()}
    # ------------------------------------------------------------- ours: per dataset
    N["ours"] = {}
    for ds in DSS:
        runs = load_ours(ds)
        o = {"n_seeds": len(runs)}
        V = lambda key, f: ms([f(r["variants"][key]) for r in runs if key in r["variants"]])  # noqa: E731
        for key in ("certified", "certified_secure", "certified_refslow"):
            o[key] = {"exit": V(key, lambda v: v["exit_rate"]), "exit_natural": V(key, lambda v: v["exit_rate_natural"]),
                      "f1": V(key, lambda v: v["report"]["macro_f1"]), "miss": V(key, lambda v: v["realised"]["miss"]),
                      "cons": V(key, lambda v: v["realised"]["cons"]),
                      "benign_fpr": V(key, lambda v: v["report"].get("benign_fpr")),
                      "attack_miss_rate": V(key, lambda v: v["report"].get("attack_miss_rate"))}
        o["expert_f1"] = ms([r["expert_report"]["macro_f1"] for r in runs])
        o["expert_miss_rate"] = ms([r["expert_report"].get("attack_miss_rate") for r in runs])
        o["screener_only_f1"] = ms([r["screener_only_report"]["macro_f1"] for r in runs])
        o["screener_leaves"] = ms([r["screener_leaves"] for r in runs])
        o["screener_nodes"] = ms([r["screener_nodes"] for r in runs])
        o["screener_depth"] = ms([r["screener_depth"] for r in runs])
        o["screener_kb"] = ms([r["screener_size_bytes"] / 1024 for r in runs])
        o["chosen_start"] = [r["variants"]["certified"].get("chosen_start") for r in runs]
        o["specialist"] = [r["variants"]["certified"].get("specialist") for r in runs]
        o["deferred_acc"] = {k: ms([r["variants"]["certified"]["deferred_accuracy"][k] for r in runs])
                             for k in ("specialist", "reference")}
        # per-class budgets vs realised loss (fast path vs reference, test split)
        tot = viol = 0
        n_at_floor = []
        for r in runs:
            v = r["variants"]["certified_refslow"]
            e, c, b = r["expert_report"]["per_class"], v["report"]["per_class"], v["budgets"]
            bud = [b[f"recall_{i}"] for i in range(len(e)) if f"recall_{i}" in b]
            n_at_floor.append(float(np.mean(np.isclose(bud, b.get("recall_0", 0.01)) | (np.array(bud) <= 0.0101))))
            for i, k in enumerate(e):
                eps = b.get(f"recall_{i}")
                if eps is None:
                    continue
                tot += 1
                viol += (e[k]["recall"] - c[k]["recall"]) > eps
        o["per_class_budget_check"] = {"pairs": tot, "above_budget": int(viol), "share_classes_at_0.01": ms(n_at_floor)}
        # ablations (delta F1 vs reference, exit)
        o["ablations"] = {}
        o["plugin_uncertified_realised"] = {k: ms([r["variants"]["abl_plugin_uncertified"]["realised"][k] for r in runs])
                                            for k in runs[0]["variants"]["abl_plugin_uncertified"]["realised"]}
        for key in [k for k in runs[0]["variants"] if k.startswith("abl_") and k != "abl_plugin_uncertified"] + \
                ["certified_secure", "certified_refslow"]:
            o["ablations"][key] = {"exit": V(key, lambda v: v["exit_rate"]),
                                   "dF1": ms([r["variants"][key]["report"]["macro_f1"] - r["expert_report"]["macro_f1"]
                                              for r in runs if key in r["variants"]]),
                                   "cons": V(key, lambda v: v["realised"]["cons"])}
        # sweeps
        o["sweeps"] = {k: {"exit": ms([r["sweeps"][k]["exit_rate"] for r in runs if k in r.get("sweeps", {})]),
                           "f1": ms([r["sweeps"][k]["macro_f1"] for r in runs if k in r.get("sweeps", {})]),
                           "cons": ms([r["sweeps"][k].get("realised", {}).get("cons") for r in runs if k in r.get("sweeps", {})])}
                       for k in runs[0].get("sweeps", {})}
        o["calibration_size"] = {n: {"exit": ms([r["calibration_size"][n]["exit_rate"] for r in runs]),
                                     "cons": ms([r["calibration_size"][n]["cons"] for r in runs])}
                                 for n in runs[0].get("calibration_size", {})}
        # guarantee validation by re-splitting
        val = {}
        for n in ("20000", "full"):
            vv = [r["validation"][n if n != "full" else max(r["validation"], key=int)] for r in runs]
            val[n] = {"R": vv[0]["R"], "n_cal": ms([x["n_cal"] for x in vv]), "exit": ms([x["exit_rate"] for x in vv]),
                      "viol_any": ms([x["viol_any"] for x in vv]), "viol_cons": ms([x["viol_cons"] for x in vv]),
                      "viol_miss": ms([x["viol_miss"] for x in vv]), "viol_recall": ms([x["viol_recall"] for x in vv]),
                      "cons": ms([x["cons"] for x in vv]), "miss": ms([x["miss"] for x in vv]),
                      "total_resplits": int(sum(x["R"] for x in vv)),
                      "total_violations": int(round(sum(x["viol_any"] * x["R"] for x in vv)))}
        o["validation"] = val
        pv = [r["validation_plugin"] for r in runs]
        o["validation_plugin"] = {"exit": ms([x["exit_rate"] for x in pv]), "viol_any": ms([x["viol_any"] for x in pv]),
                                  "viol_cons": ms([x["viol_cons"] for x in pv]), "viol_recall": ms([x["viol_recall"] for x in pv]),
                                  "total_violations": int(round(sum(x["viol_any"] * x["R"] for x in pv))),
                                  "total_resplits": int(sum(x["R"] for x in pv))}
        # evasion (feature-space perturbation toward benign leaves)
        ev = [r["evasion"] for r in runs if r.get("evasion")]
        if ev:
            o["evasion"] = {"taus": ev[0]["taus"], "efficient": np.mean([e["efficient"] for e in ev], 0).tolist(),
                            "secure": np.mean([e["secure"] for e in ev], 0).tolist()}
            evr = [r["evasion_reference_slow_path"] for r in runs if r.get("evasion_reference_slow_path")]
            if evr:
                o["evasion_reference_slow_path"] = {"efficient": np.mean([e["efficient"] for e in evr], 0).tolist(),
                                                    "secure": np.mean([e["secure"] for e in evr], 0).tolist()}
        # drift (temporal IIoT protocol)
        dk = [k for k in runs[0]["variants"] if k.startswith("drift_")]
        if dk:
            o["drift"] = {k: {"exit": V(k, lambda v: v["exit_rate"]), "miss": V(k, lambda v: v["realised"]["miss"]),
                              "cons": V(k, lambda v: v["realised"]["cons"]), "f1": V(k, lambda v: v["report"]["macro_f1"]),
                              "worst_recall_loss": V(k, lambda v: max(v["per_class_recall_loss"].values())),
                              "dF1": ms([r["variants"][k]["report"]["macro_f1"] - r["expert_report"]["macro_f1"] for r in runs])}
                          for k in dk}
            o["drift_recal_n"] = runs[0].get("drift_recal_n")
        N["ours"][ds] = o
    # ------------------------------------------------------------- capture split (CICIoMT2024, 3 seeds)
    cap = load_ours("ciciomt2024", "-capture")
    if cap:
        c = {"n_seeds": len(cap), "expert_f1": ms([r["expert_report"]["macro_f1"] for r in cap])}
        for key in cap[0]["variants"]:
            v = [r["variants"][key] for r in cap]
            c[key] = {"exit": ms([x["exit_rate"] for x in v]), "f1": ms([x["report"]["macro_f1"] for x in v]),
                      "cons": ms([x["realised"]["cons"] for x in v]), "miss": ms([x["realised"]["miss"] for x in v])}
        c["validation"] = {"full": {"viol_any": ms([r["validation"][max(r["validation"], key=int)]["viol_any"] for r in cap]),
                                    "exit": ms([r["validation"][max(r["validation"], key=int)]["exit_rate"] for r in cap]),
                                    "R": cap[0]["validation"][max(cap[0]["validation"], key=int)]["R"]}}
        cr = []
        for f in sorted(glob.glob(f"{ROOT}/c-ciciomt2024-capture/run/kaggle_output/ciciomt2024/seed*/c_results.json")):
            cr.append(json.load(open(f)))
        c["timing"] = {m: ms([x[m]["timing"]["us_per_flow_b1024_median"] for x in cr if m in x and x[m].get("timing")])
                       for m in ("DecisionTree", "LightGBM", "RandomForest", "XGBvec", OURS, OURS + "-secure", OURS + "-refslow")}
        c["f1_baselines"] = {m: ms([x[m]["report"]["macro_f1"] for x in cr if m in x and "report" in x[m]])
                             for m in ("DecisionTree", "LightGBM", "RandomForest")}
        N["capture"] = c
    # ------------------------------------------------------------- per-method extras (size, b1 latency, natural)
    ext = df.groupby(["dataset", "method"]).agg(size_kb=("size_bytes", lambda s: s.mean() / 1024),
                                                b1=("latency_b1_us", "median"), b1p95=("latency_b1_p95_us", "median"),
                                                nat=("us_per_flow_natural", "mean"), train_s=("train_seconds", "mean"))
    N["extras"] = {f"{d}|{m}": {k: (None if pd.isna(v) else float(v)) for k, v in r.items()} for (d, m), r in ext.iterrows()}
    # natural-mix ranks
    rn = []
    for (ds, seed), g in df[df["method"].isin(methods) & df["us_per_flow_natural"].notna()].groupby(["dataset", "seed"]):
        rr = g.set_index("method")["us_per_flow_natural"].rank()
        rn.append(rr)
    N["avg_rank_natural_cost"] = pd.concat(rn, axis=1).mean(1).sort_values().to_dict() if rn else {}
    json.dump(N, open("paper/numbers.json", "w"), indent=1, default=float)
    # ------------------------------------------------------------- summary print
    print("criterion overall:", {k: N["summary"]["criterion_full_test"][k] for k in ("ours_perf_rank", "ours_eff_rank", "met")})
    for ds, c in N["summary"].get("criterion_per_dataset", {}).items():
        print(" ", ds, c["ours_perf_rank"], c["ours_eff_rank"], c["met"])
    for m in ("macro_f1", "us_per_flow"):
        s = N["stats"][m]
        print(m, "Friedman p=%.2g CD=%.2f n=%d k=%d" % (s["friedman_p"], s["cd_0.05"], s["n_blocks"], s["k"]),
              {a: round(b, 2) for a, b in s["avg_rank"].items()})
        print("   wilcoxon:", {a: (round(b["p_holm"], 4), b["wins"], b["losses"]) for a, b in s["wilcoxon_vs_ours"].items()})
    print("natural-mix cost ranks", {a: round(b, 2) for a, b in N["avg_rank_natural_cost"].items()})
    for ds, o in N["ours"].items():
        print(ds, "exit %.3f F1 %.4f ref %.4f fastonly-dF1 %+.4f screener-only %.4f" % (
            o["certified"]["exit"]["mean"], o["certified"]["f1"]["mean"], o["expert_f1"]["mean"],
            o["certified_refslow"]["f1"]["mean"] - o["expert_f1"]["mean"], o["screener_only_f1"]["mean"]),
            "valid", {n: (v["total_violations"], v["total_resplits"]) for n, v in o["validation"].items()},
            "plugin", (o["validation_plugin"]["total_violations"], o["validation_plugin"]["total_resplits"]),
            "budget", o["per_class_budget_check"])


if __name__ == "__main__":
    main()
