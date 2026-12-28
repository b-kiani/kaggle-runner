"""Revision 2: numbers for Table 3 (dispersion), Tables 9/A2 (calibration shortfall), Table 13 (conditional risk at other
attack shares) and Table A6 (paired cost ratios). Writes analysis/revision2/tables.json."""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "analysis")
from r2lib import DS, load, published  # noqa: E402

R = pd.read_csv("analysis/out/rows.csv")
out = {"cost": {}, "ratio": {}, "shortfall": {}, "baserate": {}}

# ------------------------------------------------------------ costs: mean and range over seeds, paired ratios
R = R[R.us_per_flow.notna()]
for ds in DS:
    p = R[R.dataset == ds].pivot_table(index="seed", columns="method", values="us_per_flow")
    ours = "Ours" if "Ours" in p else [c for c in p if c.startswith("Ours")][0]
    out["cost"][ds] = {m: {"mean": p[m].mean(), "min": p[m].min(), "max": p[m].max(), "n": int(p[m].notna().sum())} for m in p}
    q = p.div(p[ours], axis=0)
    out["ratio"][ds] = {m: {"median": q[m].median(), "min": q[m].min(), "max": q[m].max()} for m in q}

# ------------------------------------------------------------ calibration flows needed for the requested 1% budget
A = 0.05 / 5
NEED = next(n for n in range(100, 5000) if 2 * (1 - A ** (1 / n)) <= 0.01)       # testing flows per class
out["need_testing_flows"] = NEED
for ds in list(DS) + ["toniot"]:
    try:
        D = [load(ds, s) for s in range(5)]
    except FileNotFoundError:
        continue
    C = [str(c) for c in D[0]["classes"]]
    n = np.array([np.bincount(d["y_cal_b"], minlength=len(C)) for d in D])
    eps = np.zeros(n.shape)
    test_n = np.zeros(n.shape)
    same = []
    for s, d in enumerate(D):
        r = published(d, seed=s)
        same.append(bool(np.array_equal(r.exit_mask_, d["mask_efficient"])))
        for k, v in r.class_eps_.items():
            eps[s, int(k)] = v
            test_n[s, int(k)] = math.log(A) / math.log(1 - v / 2) if v > 0.01 + 1e-12 else np.nan
    med_n, med_eps = np.median(n, 0), np.median(eps, 0)
    short = [k for k in range(len(C)) if med_eps[k] > 0.01 + 1e-12]
    out["shortfall"][ds] = {"exit_sets_reproduced": same, "classes": C, "n_cal_b": med_n.tolist(), "eps": med_eps.tolist(), "not_1pct": len(short),
                            "not_1pct_per_seed": (eps > 0.01 + 1e-12).sum(1).tolist(),
                            "extra": {C[k]: int(max(NEED - med_n[k], 0)) for k in short}, "extra_half": {C[k]: int(max(2 * NEED - med_n[k], 0)) for k in short}}

# ------------------------------------------------------------ share of expert-flagged flows cleared at other attack shares
for ds in DS:
    rows = {}
    for s in range(5):
        d = load(ds, s)
        l, e, y, c = d["leaf_test"], d["ref_test"], d["y_test"], d["leaf_class"]
        ex = d["mask_efficient"].astype(bool)[l]
        clear = ex & (c[l] == 0)
        att = y != 0
        for pa in ("bench", 0.1, 0.01, 0.001):
            w = np.ones(len(y)) if pa == "bench" else np.where(att, pa / att.sum(), (1 - pa) / (~att).sum())
            f = e != 0
            rows.setdefault(str(pa), []).append([float((w * (clear & f)).sum() / (w * f).sum()), float((w * (clear & f & att)).sum() / (w * (f & att)).sum()),
                                                 float((w * f).sum() / w.sum()), float((w * (clear & f)).sum() / w.sum())])
    out["baserate"][ds] = {k: dict(zip(("cond_miss", "cond_miss_attacks", "flagged_share", "marg_miss"), np.mean(v, 0).tolist())) | {"max_cond": float(np.max(v, 0)[0]), "max_cond_att": float(np.max(v, 0)[1])}
                           for k, v in rows.items()}
json.dump(out, open("analysis/revision2/tables.json", "w"), indent=1, default=float)
print("need", NEED)
for ds, v in out["shortfall"].items():
    print(ds, "not at 1%:", v["not_1pct"], v["not_1pct_per_seed"], "extra", v["extra"], "all reproduced", all(v["exit_sets_reproduced"]))
for ds, v in out["baserate"].items():
    print(ds, {k: {a: round(100 * b, 4) for a, b in x.items()} for k, x in v.items()})
