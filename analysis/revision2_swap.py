"""Revision 2: swapping the roles of calibration splits A and B (order on A / test on B and order on B / test on A, each at
delta/2), for the two datasets whose splits A, B and test are random parts of one pool. Compared with the published
five-start procedure. Re-splits: A, B and test are pooled and re-partitioned at random (tree and expert stay fixed; they
never saw these flows during training).   usage: python3 analysis/revision2_swap.py ciciomt2024 [R]"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "analysis")
from r2lib import B, LeafRouter, certa2, certify_starts, load, macro_f1, realised  # noqa: E402

ds = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 100
MODES = ("feasible_budget",)


def swap(d, A, Bs):
    st = [("A", m, "B") for m in MODES] + [("B", m, "A") for m in MODES]
    sel = tuple(np.concatenate(t) for t in zip(A, Bs))
    return certify_starts(lambda: LeafRouter(d["leaves"], d["leaf_class"]), {"A": A, "B": Bs}, {"A": A, "B": Bs, "_select": sel}, st, B["delta"])


def bud(r):
    v = np.array(list(r.class_eps_.values()))
    return {"at_1pct": int((v <= .01 + 1e-12).sum()), "gt2": int((v > .02).sum()), "gt5": int((v > .05).sum()), "gt10": int((v > .1).sum()), "max": float(v.max())}


T3 = lambda d, q: (d[f"leaf_{q}"], d[f"ref_{q}"], d[f"y_{q}"])  # noqa: E731
out = {"dataset": ds, "R": R, "point": {"certa": [], "swap": []}, "resplit": {"certa": [], "swap": []}}
t0 = time.time()
for s in range(5):
    d = load(ds, s)
    A, Bs, te = T3(d, "cal_a"), T3(d, "cal_b"), T3(d, "test")
    for name, r in (("certa", certa2(d, s)), ("swap", swap(d, A, Bs))):
        x = realised(r.exit_mask_, d["leaf_class"], *te, r.class_eps_)
        ex = r.exit_mask_[te[0]]
        fin = np.where(ex, d["leaf_class"][te[0]], te[1])
        out["point"][name].append({"share": x["share"], "cons": x["cons"], "miss": x["miss"], "excess": x["excess"], "start": getattr(r, "start_", None),
                                   "dF1": macro_f1(te[2], fin) - macro_f1(te[2], te[1]), **bud(r), "eps": {str(k): v for k, v in r.class_eps_.items()}})
    pool = tuple(np.concatenate(t) for t in zip(A, Bs, te))
    na, nb = len(A[0]), len(Bs[0])
    rng = np.random.default_rng(1000 + s)
    acc = {"certa": [], "swap": []}
    for rep in range(R):
        p = rng.permutation(len(pool[0]))
        a, b, e = (tuple(q[i] for q in pool) for i in (p[:na], p[na:na + nb], p[na + nb:]))
        d2 = {**d, "leaf_cal_a": a[0], "ref_cal_a": a[1], "y_cal_a": a[2]}
        for name, r in (("certa", certa2(d2, rep, pool=b)), ("swap", swap(d, a, b))):
            x = realised(r.exit_mask_, d["leaf_class"], *e, r.class_eps_)
            z = realised(r.exit_mask_, d["leaf_class"], *pool, r.class_eps_)
            acc[name].append([x["share"], x["miss"] > .001 or x["cons"] > .01 or x["excess"] > 0, z["miss"] > .001 or z["cons"] > .01 or z["excess"] > 0, bud(r)["at_1pct"]])
    for k, v in acc.items():
        out["resplit"][k].append(dict(zip(("share", "viol", "viol_pool", "at_1pct"), np.mean(np.array(v, float), 0).tolist())))
    print(ds, s, round(time.time() - t0), {k: (round(out["point"][k][-1]["share"], 4), out["point"][k][-1]["at_1pct"], out["resplit"][k][-1]) for k in acc}, flush=True)
    json.dump(out, open(f"analysis/revision2/swap_{ds}.json", "w"), indent=1, default=float)
