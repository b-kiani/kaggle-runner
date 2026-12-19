"""Revision analyses that only need the outputs of the published runs (stages G, O, C on the results branch).

usage: python3 analysis/revision_existing.py --root <results-branch>/results --out analysis/revision

Writes CSV/JSON used for the revised manuscript:
  perclass_<ds>.csv        Table A2 / S1: per-class budget, realised loss vs expert, recall (expert, CERTA with
                           expert as slow path, deployed CERTA), simultaneous 95% Clopper-Pearson lower bound
  table9.csv               Table 9 summary per dataset
  natural.csv              Section 4.10: macro-F1 and fast-path share on the natural traffic mix
  leafstats.csv            Section 5: screener leaves, exit leaves, rule depth, sizes
  capture_perclass.csv     Table 15: CICIoMT2024 per-class recall, random vs capture-level split
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import beta

DS = {"ciciot2023": "CICIoT2023", "ciciomt2024": "CICIoMT2024", "ciciiot2025": "CIC IIoT 2025"}
DELTA, M = 0.05, 5


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def c_path(root, ds, s, f, name=None):
    name = name or f"c-{ds}-s{s}"
    return os.path.join(root, name, "run", "kaggle_output", ds, f"seed{s}", f)


def n_from_budget(eps):
    """invert eps_k = 2 * (1 - (delta/m)^(1/n)) for budgets above eps_recall"""
    return float(np.log(DELTA / M) / np.log(1 - eps / 2)) if eps > 0.0100001 else np.nan


def cp_lower(k, n, alpha):
    return 0.0 if k <= 0 else float(beta.ppf(alpha, k, n - k + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="analysis/revision")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t9, nat, leaf = [], [], []
    for ds, dsn in DS.items():
        rows = []
        for s in range(5):
            o = load(c_path(a.root, ds, s, "ours.json"))
            cr = load(c_path(a.root, ds, s, "c_results.json"))
            if not o:
                continue
            e = o["XGBvec"]
            v = e["variants"]["certified"]
            rs = v["report_reference_slow_path"]["per_class"]
            dep = v["report"]["per_class"]
            ex = e["expert_report"]["per_class"]
            for k, (cname, st) in enumerate(dep.items()):
                b = v["budgets"].get(f"recall_{k}")
                rows.append(dict(dataset=dsn, seed=s, cls=k, name=cname, eps_k=b, n_B_est=n_from_budget(b) if b else np.nan,
                                 loss_vs_expert=v["per_class_recall_loss"].get(cname, np.nan), support=st["support"],
                                 succ_dep=int(round(st["recall"] * st["support"])), recall_dep=st["recall"],
                                 recall_expert=ex[cname]["recall"], recall_refslow=rs[cname]["recall"]))
            # natural traffic mix
            g_o = load(os.path.join(a.root, f"o-{ds}", "run", "kaggle_output", ds, f"seed{s}", "g_results.json")) or {}
            g = load(os.path.join(a.root, f"g-{ds}", "run", "kaggle_output", ds, f"seed{s}", "g_results.json")) or {}
            row = dict(dataset=dsn, seed=s, certa_f1=v["report"]["macro_f1"], certa_f1_natural=v["report_natural"]["macro_f1"],
                       share=v["exit_rate"], share_natural=v["exit_rate_natural"])
            for nm, src in (("expert", g_o.get("XGBvec")), ("xgboost", g.get("XGBoost")), ("catboost", g.get("CatBoost")),
                            ("tabm", g.get("TabM"))):
                if src and "report_natural" in src:
                    row[f"{nm}_f1"] = src["report"]["macro_f1"]
                    row[f"{nm}_f1_natural"] = src["report_natural"]["macro_f1"]
            for nm in ("RandomForest", "DecisionTree", "LightGBM"):
                if cr and nm in cr and "report_natural" in cr[nm]:
                    row[f"{nm.lower()}_f1_natural"] = cr[nm]["report_natural"]["macro_f1"]
            nat.append(row)
            r = v["rules"]
            depths = [len(x["conditions"]) for x in r["rules"]]
            leaf.append(dict(dataset=dsn, seed=s, screener_leaves=e["screener_leaves"], screener_depth=e["screener_depth"],
                             screener_MB=e["screener_size_bytes"] / 1e6, exit_leaves=r["exit_leaves"], exit_share=r["exit_share"],
                             top25_share=r["top_share"], top25_median_rule_len=float(np.median(depths)),
                             certa_MB=(cr or {}).get("Ours", {}).get("size_bytes", np.nan) / 1e6))
        df = pd.DataFrame(rows)
        if df.empty:
            continue
        df.to_csv(os.path.join(a.out, f"perclass_seedwise_{ds}.csv"), index=False)
        g = df.groupby(["cls", "name"]).agg(eps_k=("eps_k", "median"), n_B_est=("n_B_est", "median"), loss_max=("loss_vs_expert", "max"),
                                            recall_expert=("recall_expert", "mean"), recall_refslow=("recall_refslow", "mean"),
                                            recall_dep=("recall_dep", "mean"), succ=("succ_dep", "sum"), n=("support", "sum")).reset_index()
        K = len(g)
        g["LB"] = [cp_lower(k, n, 0.05 / K) for k, n in zip(g.succ, g.n)]
        g["over_budget_pairs"] = df.assign(o=df.loss_vs_expert > df.eps_k + 1e-12).groupby("cls").o.sum().values
        g.to_csv(os.path.join(a.out, f"perclass_{ds}.csv"), index=False)
        worst = g.sort_values("recall_dep").iloc[0]
        t9.append(dict(dataset=dsn, classes=K, at_1pct=int((g.eps_k <= 0.0100001).sum()), gt_5pct=int((g.eps_k > 0.05).sum()),
                       gt_10pct=int((g.eps_k > 0.10).sum()), median_eps=float(g.eps_k.median()), max_eps=float(g.eps_k.max()),
                       expert_recall_lt_05=int((g.recall_expert < 0.5).sum()),
                       expert_low_classes="; ".join(f"{n} ({r:.2f})" for n, r in zip(g.name, g.recall_expert) if r < 0.5),
                       lowest_deployed=f"{worst['name']} {worst.recall_dep:.3f} (LB {worst.LB:.3f})",
                       max_loss_vs_expert=float(g.loss_max.max()), class_seed_pairs_over_budget=int(g.over_budget_pairs.sum())))
    pd.DataFrame(t9).to_csv(os.path.join(a.out, "table9.csv"), index=False)
    pd.DataFrame(nat).to_csv(os.path.join(a.out, "natural_seedwise.csv"), index=False)
    pd.DataFrame(nat).groupby("dataset").mean(numeric_only=True).drop(columns="seed").to_csv(os.path.join(a.out, "natural.csv"))
    pd.DataFrame(leaf).groupby("dataset").mean(numeric_only=True).drop(columns="seed").to_csv(os.path.join(a.out, "leafstats.csv"))
    # capture-level split vs random split, CICIoMT2024
    cap = []
    for s in range(3):
        oc = load(c_path(a.root, "ciciomt2024", s, "ours.json", name="c-ciciomt2024-capture"))
        orr = load(c_path(a.root, "ciciomt2024", s, "ours.json"))
        if not oc or not orr:
            continue
        for split, o in (("capture", oc), ("random", orr)):
            e = o["XGBvec"]
            v = e["variants"]["certified"]
            for cname, st in v["report"]["per_class"].items():
                cap.append(dict(split=split, seed=s, name=cname, recall_certa=st["recall"], support=st["support"],
                                recall_expert=e["expert_report"]["per_class"][cname]["recall"],
                                f1_expert=e["expert_report"]["per_class"][cname]["f1"], precision_expert=e["expert_report"]["per_class"][cname]["precision"]))
            cap.append(dict(split=split, seed=s, name="__macro__", recall_certa=v["report"]["macro_f1"], recall_expert=e["expert_report"]["macro_f1"],
                            support=np.nan, f1_expert=e["expert_report"]["benign_fpr"], precision_expert=np.nan))
    cdf = pd.DataFrame(cap)
    if not cdf.empty:
        p = cdf.pivot_table(index="name", columns="split", values=["recall_expert", "recall_certa", "f1_expert", "precision_expert"], aggfunc="mean")
        p.columns = ["_".join(c) for c in p.columns]
        p["drop_expert"] = p["recall_expert_random"] - p["recall_expert_capture"]
        p.sort_values("drop_expert", ascending=False).to_csv(os.path.join(a.out, "capture_perclass.csv"))
    print(pd.DataFrame(t9).to_string())


if __name__ == "__main__":
    main()
