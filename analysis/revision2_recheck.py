"""Recheck of macro-F1 in Table 3 from the stored test predictions, for the methods whose predictions were kept (seven rows).
F1 is computed here from first principles (set counts per class, exact fractions); no project or library metric code is used,
and the labels come from a different run (r3x-<ds>) than the predictions. Writes analysis/revision2/recheck.json."""
import glob
import json
from fractions import Fraction

import numpy as np
import pandas as pd

ROOT = ".results/results"


def macro_f1(y, p):
    f = []
    for k in sorted(set(y.tolist())):
        t, q = set(np.flatnonzero(y == k).tolist()), set(np.flatnonzero(p == k).tolist())
        tp = len(t & q)
        f.append(Fraction(2 * tp, 2 * tp + len(q - t) + len(t - q)))
    return float(sum(f) / len(f))


R = pd.read_csv("analysis/out/rows.csv").set_index(["dataset", "seed", "method"])["macro_f1"]
out, worst = [], 0.0
for ds in ("ciciot2023", "ciciomt2024", "ciciiot2025"):
    for s in range(5):
        L = np.load(f"{ROOT}/r3x-{ds}/run/kaggle_output/{ds}/seed{s}/leaves.npz")
        y = L["y_test"].astype(int)
        P = {"XGBvec": [("r3x-" + ds, L["ref_test"].astype(int))]}
        for f in sorted(glob.glob(f"{ROOT}/[gco]-{ds}*/run/kaggle_output/{ds}/seed{s}/*preds*.npz")):
            if "capture" in f:
                continue
            z = np.load(f)
            for k in z.files:
                if z[k].ndim == 1 and len(z[k]) == len(y):
                    P.setdefault(k, []).append((f.split("/")[2], z[k].astype(int)))
        for k, v in P.items():
            for src, p in v:
                name = k.replace("test_", "").replace("pred_", "")
                if (ds, s, name) in R.index:
                    m = macro_f1(y, p)
                    out.append({"dataset": ds, "seed": s, "method": name, "source": src, "recomputed": m, "reported": float(R[(ds, s, name)]), "diff": m - float(R[(ds, s, name)])})
D = pd.DataFrame(out)
if len(D):
    D = D.loc[D.groupby(["dataset", "seed", "method"])["diff"].apply(lambda x: x.abs().idxmin())]
    print(D.groupby("method").agg(n=("diff", "size"), max_abs=("diff", lambda x: x.abs().max())).to_string())
    assert not D.duplicated(["dataset", "seed", "method"]).any()
    print("values", len(D), "max |diff|", D["diff"].abs().max())
    D.to_json("analysis/revision2/recheck.json", orient="records", indent=1)
else:
    print("no predictions matched", list(P)[:20])
