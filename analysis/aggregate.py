"""Collect the final runs (stages G, T, C for every dataset and seed) into tidy tables.

usage: python3 analysis/aggregate.py [--root .results/results] [--out analysis/out]

Writes:
  rows.csv        one row per (dataset, seed, method): detection metrics (full test and the shared
                  stratified subsample), single-thread CPU cost, size, training time
  ranks.csv       per-block ranks (block = dataset x seed) by macro-F1 and by CPU cost
  summary.json    means/sds per dataset and method, average ranks, the target criterion check
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

DATASETS = {
    "ciciot2023": "CICIoT2023",
    "ciciomt2024": "CICIoMT2024",
    "ciciiot2025": "CIC IIoT 2025",
}
OURS = "Ours"            # key used in the runs; renamed for display by the paper scripts
G_MODELS = ["XGBvec", "XGBoost", "CatBoost", "MLP", "EarlyExit-DNN", "TabM", "RealMLP"]
C_MODELS = ["DecisionTree", "LightGBM", "RandomForest", "TwoStage-DT-Ens"]


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


SUFFIX = ""   # experiment-name suffix of the final runs, e.g. "-v1" (set from the command line)


def _find(root, stage, ds, seed, fname):
    names = [f"{stage}-{ds}{SUFFIX}"] + ([f"{stage}-{ds}{SUFFIX}-s{seed}"] if stage == "c" else [])
    for nm in names:
        path = os.path.join(root, nm, "run", "kaggle_output", ds, f"seed{seed}", fname)
        if os.path.exists(path):
            return path
    return None


RERUNS = ["tabm"]   # baselines re-run after a fix: g-<ds>-<tag> (fit) and c-<ds>-<tag>-s<seed> (timing)


def _load_rerun(root, stage, ds, seed, fname):
    """Results of re-run baselines; a re-run entry replaces the failed one of the main run."""
    out = {}
    for tag in RERUNS:
        nm = f"{stage}-{ds}-{tag}{SUFFIX}" + (f"-s{seed}" if stage == "c" else "")
        d = _load(os.path.join(root, nm, "run", "kaggle_output", ds, f"seed{seed}", fname))
        out.update({k: v for k, v in (d or {}).items() if isinstance(v, dict) and "error" not in v})
    return out


def _metrics(rep, prefix=""):
    if not rep:
        return {}
    return {prefix + "macro_f1": rep["macro_f1"], prefix + "mcc": rep["mcc"],
            prefix + "balanced_accuracy": rep["balanced_accuracy"], prefix + "accuracy": rep["accuracy"],
            prefix + "benign_fpr": rep.get("benign_fpr"), prefix + "attack_miss_rate": rep.get("attack_miss_rate")}


def collect(root):
    rows = []
    for ds in DATASETS:
        for seed in range(10):
            g = _load(_find(root, "g", ds, seed, "g_results.json") or "")
            go = _load(_find(root, "o", ds, seed, "g_results.json") or "")   # reference expert (stage O)
            if go:
                g = {**(g or {}), **{k: v for k, v in go.items() if k != "Ours"}}
            c = _load(_find(root, "c", ds, seed, "c_results.json") or "")
            g_re, c_re = _load_rerun(root, "g", ds, seed, "g_results.json"), _load_rerun(root, "c", ds, seed, "c_results.json")
            if g_re:
                g = {**(g or {}), **g_re}
            if c_re:
                c = {**(c or {}), **c_re}
            o = _load(_find(root, "c", ds, seed, "ours.json") or "")
            t = _load(_find(root, "t", ds, seed, "t_results.json") or "")
            if not (g or c or o or t):
                continue
            timing = {k: v.get("timing") for k, v in (c or {}).items() if isinstance(v, dict)}
            timing_nat = {k: v.get("timing_natural") for k, v in (c or {}).items() if isinstance(v, dict)}

            def row(method, rep=None, rep_sub=None, size=None, train_s=None, extra=None):
                r = {"dataset": ds, "seed": seed, "method": method, **_metrics(rep), **_metrics(rep_sub, "sub_"),
                     "size_bytes": size, "train_seconds": train_s}
                tm = timing.get(method)
                if tm:
                    r.update({"us_per_flow": tm["us_per_flow_b1024_median"], "us_per_flow_mean": tm["us_per_flow_b1024_mean"],
                              "latency_b1_us": tm["latency_us_b1_median"], "latency_b1_p95_us": tm["latency_us_b1_p95"]})
                tn = timing_nat.get(method)
                if tn:
                    r.update({"us_per_flow_natural": tn["us_per_flow_b1024_median"],
                              "latency_b1_us_natural": tn["latency_us_b1_median"]})
                r.update(extra or {})
                rows.append(r)
            for m in G_MODELS:
                v = (g or {}).get(m)
                if v and "error" not in v:
                    row(m, v.get("report"), v.get("report_sub"), v.get("size_bytes"), v.get("train_seconds"))
            for m in C_MODELS:
                v = (c or {}).get(m)
                if v and "error" not in v and "report" in v:
                    row(m, v.get("report"), v.get("report_sub"), v.get("size_bytes"), v.get("train_seconds"))
            if o:
                exp_name = next(iter(o))
                e = o[exp_name]
                if "error" not in e:
                    for key, name in (("certified", OURS), ("certified_secure", OURS + "-secure"),
                                      ("certified_refslow", OURS + "-refslow")):
                        v = e["variants"].get(key)
                        if not v:
                            continue
                        size = ((c or {}).get(name) or {}).get("size_bytes")
                        row(name, v["report"], v.get("report_sub"), size, None,
                            {"exit_rate": v["exit_rate"], "exit_rate_natural": v["exit_rate_natural"],
                             "expert": exp_name, "cons_realised": v["realised"]["cons"],
                             "miss_realised": v["realised"]["miss"]})
            if t:
                r = {"dataset": ds, "seed": seed, "method": "TabPFN-v2", **_metrics(t.get("report_sub"), "sub_"),
                     "us_per_flow_gpu": t.get("us_per_flow_gpu")}
                rows.append(r)
    return pd.DataFrame(rows)


def block_ranks(df, metric, ascending, methods=None):
    out = []
    for (ds, seed), g in df.groupby(["dataset", "seed"]):
        g = g.dropna(subset=[metric])
        if methods is not None:
            g = g[g["method"].isin(methods)]
        r = g.set_index("method")[metric].rank(ascending=ascending, method="average")
        for m, v in r.items():
            out.append({"dataset": ds, "seed": seed, "method": m, f"rank_{metric}": v})
    return pd.DataFrame(out)


def criterion(avg_perf, avg_eff, ours=OURS):
    """Target: ours top-2 in performance and top-2 in efficiency; best performer not top-2 in efficiency."""
    perf_order = avg_perf.sort_values().index.tolist()     # rank 1 = best
    eff_order = avg_eff.sort_values().index.tolist()
    best = perf_order[0]
    return {"perf_order": perf_order, "eff_order": eff_order, "ours_perf_rank": perf_order.index(ours) + 1,
            "ours_eff_rank": eff_order.index(ours) + 1 if ours in eff_order else None, "best_performer": best,
            "best_performer_eff_rank": eff_order.index(best) + 1 if best in eff_order else None,
            # the best performer must not also be among the two most efficient methods - unless it is ours
            "met": (perf_order.index(ours) < 2 and ours in eff_order and eff_order.index(ours) < 2
                    and (best == ours or best not in eff_order[:2]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".results/results")
    ap.add_argument("--out", default="analysis/out")
    # not competitors: the secure variant and the reference-slow-path variant of ours, and the reference
    # expert alone (it defines the guarantee but is not deployed)
    ap.add_argument("--exclude", nargs="*", default=[OURS + "-secure", OURS + "-refslow", "XGBvec"])
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = a.suffix
    os.makedirs(a.out, exist_ok=True)
    df = collect(a.root)
    df.to_csv(os.path.join(a.out, "rows.csv"), index=False)
    main_methods = [m for m in df["method"].unique() if m not in a.exclude and m != "TabPFN-v2"]
    rp = block_ranks(df, "macro_f1", ascending=False, methods=main_methods)
    re_ = block_ranks(df, "us_per_flow", ascending=True, methods=main_methods)
    rs = block_ranks(df, "sub_macro_f1", ascending=False,
                     methods=[m for m in df["method"].unique() if m not in a.exclude])
    ranks = rp.merge(re_, on=["dataset", "seed", "method"], how="outer").merge(rs, on=["dataset", "seed", "method"], how="outer")
    ranks.to_csv(os.path.join(a.out, "ranks.csv"), index=False)
    summary = {"n_blocks": int(df.groupby(["dataset", "seed"]).ngroups)}
    agg_cols = ["macro_f1", "mcc", "balanced_accuracy", "benign_fpr", "attack_miss_rate", "sub_macro_f1",
                "us_per_flow", "latency_b1_us", "size_bytes", "exit_rate", "exit_rate_natural"]
    per_ds = {}
    for ds, g in df.groupby("dataset"):
        per_ds[ds] = {}
        for m, gm in g.groupby("method"):
            per_ds[ds][m] = {c: {"mean": float(gm[c].mean()), "sd": float(gm[c].std(ddof=1)) if gm[c].notna().sum() > 1 else 0.0,
                                 "n": int(gm[c].notna().sum())}
                             for c in agg_cols if c in gm and gm[c].notna().any()}
    summary["per_dataset"] = per_ds
    avg_p = ranks.groupby("method")["rank_macro_f1"].mean().dropna()
    avg_e = ranks.groupby("method")["rank_us_per_flow"].mean().dropna()
    avg_s = ranks.groupby("method")["rank_sub_macro_f1"].mean().dropna()
    summary["avg_rank_macro_f1"] = avg_p.sort_values().to_dict()
    summary["avg_rank_us_per_flow"] = avg_e.sort_values().to_dict()
    summary["avg_rank_sub_macro_f1"] = avg_s.sort_values().to_dict()
    if OURS in avg_p.index:
        summary["criterion_full_test"] = criterion(avg_p, avg_e)
        summary["criterion_per_dataset"] = {}
        for ds in ranks["dataset"].unique():
            r = ranks[ranks["dataset"] == ds]
            if OURS not in set(r.dropna(subset=["rank_macro_f1"])["method"]):
                continue
            summary["criterion_per_dataset"][ds] = criterion(r.groupby("method")["rank_macro_f1"].mean().dropna(),
                                                             r.groupby("method")["rank_us_per_flow"].mean().dropna())
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in summary if k.startswith(("avg_rank", "criterion_full"))}, indent=1))


if __name__ == "__main__":
    main()
