"""Revision 2, certification analyses on the leaf-level exports (r3x-<ds>). One process per dataset.

  resplits  200 random re-splits per seed of (calibration B + test), same random streams as Table 5:
            published CERTA, cross-fitted CERTA (K = 2: the two halves of B swap roles; K = 5), marginal procedures.
            Every procedure is judged on the evaluation part (as in Table 5) and on the whole pool, against its own risks
            and against per-class budgets.
  point     exit sets on the actual calibration split B, evaluated on the test split
  counts    classes that cannot be certified at the requested 1% and the calibration flows they would need
  blocks    CIC IIoT 2025: re-splits by contiguous blocks of windows instead of single windows
  condmiss  conditional miss certificate at several budgets
usage: python3 analysis/revision2_cert.py ciciiot2025 [R]
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "analysis")
from r2lib import *  # noqa: F401,F403,E402
from r2lib import (B, EPS_COND, LeafRouter, certa2, crossfit, load, macro_f1, per_leaf, plugin, published, realised,  # noqa: E402
                   union_prefix)
from certified import DEFAULT_STARTS, min_certifiable_eps  # noqa: E402

ds = sys.argv[1]
R = int(sys.argv[2]) if len(sys.argv) > 2 else 200
MODES_CF = ("feasible_budget",)


def marginal(d, seed, pool, multi):
    b = dict(B) if multi else {**B, "eps_miss": 1.0}
    r = LeafRouter(d["leaves"], d["leaf_class"], labels=False, budgets=b)
    r.fit_multistart_leaves(d["leaf_cal_a"], d["ref_cal_a"], None, pool[0], pool[1], None,
                            starts=DEFAULT_STARTS if multi else (("A", "agreement"),), split_seed=seed)
    return r


FULL = lambda d: (d["leaf_cal_b"], d["ref_cal_b"], d["y_cal_b"])  # noqa: E731
HOEFF = lambda n: np.sqrt(np.log(1 / B["delta"]) / (2 * n))  # noqa: E731
# own: which risks each procedure claims to control ("m" miss, "c" disagreement, "k" per-class at its own budgets, "a" R_miss|A)
OWN = {"certa": "mcka", "crossfit2": "mck", "crossfit5": "mck", "marginal_one": "c", "marginal_multi": "mc", "plugin_nominal": "mck",
       "plugin_datadet": "mck", "hoeffding": "mck", "union_prefix": "mck", "union_own": "mck", "per_leaf": "mck"}
PROC = {"certa": lambda d, s, p: certa2(d, s, pool=p),
        "crossfit2": lambda d, s, p: crossfit(d, s, 2, True, MODES_CF, pool=p),
        "crossfit5": lambda d, s, p: crossfit(d, s, 5, True, MODES_CF, pool=p),
        "marginal_one": lambda d, s, p: marginal(d, s, p, False),
        "marginal_multi": lambda d, s, p: marginal(d, s, p, True),
        "plugin_nominal": lambda d, s, p: plugin(d, p, nominal=True),
        "plugin_datadet": lambda d, s, p: plugin(d, p),
        "hoeffding": lambda d, s, p: plugin(d, p, margin=HOEFF),
        "union_prefix": lambda d, s, p: union_prefix(d, p, own=False),
        "union_own": lambda d, s, p: union_prefix(d, p),
        "per_leaf": lambda d, s, p: per_leaf(d, p)}


def judge(name, r, d, l, e, y, eps_certa):
    """violations against the procedure's own risks and budgets, and against the per-class budgets CERTA was certified at"""
    x = realised(r.exit_mask_, d["leaf_class"], l, e, y, r.class_eps_ or {})
    fl = e != 0
    ex = r.exit_mask_[l]
    cm = float((ex & (d["leaf_class"][l] == 0) & fl).sum() / max(fl.sum(), 1))
    v = {"m": x["miss"] > B["eps_miss"], "c": x["cons"] > B["eps_cons"], "k": x["excess"] > 0, "a": cm > EPS_COND}
    lk = x["loss_k"]
    vc = max([lk[k] - b for k, b in eps_certa.items() if k < len(lk) and (y == k).any()], default=-1.0) > 0
    return {"share": x["share"], "miss": x["miss"], "cons": x["cons"], "cond_miss": cm, "v_own": any(v[q] for q in OWN[name]),
            "v_miss": v["m"], "v_cons": v["c"], "v_rec_own": v["k"], "v_cond": v["a"], "v_rec_certa": bool(vc)}


def summarise(rows):
    k = rows[0].keys()
    o = {q: float(np.mean([r[q] for r in rows])) for q in k}
    o["n"] = len(rows)
    return o


def budgets_of(r):
    v = np.array(list((r.class_eps_ or {}).values()))
    return {} if not len(v) else {"at_1pct": int((v <= 0.01 + 1e-12).sum()), "gt2": int((v > .02).sum()), "gt5": int((v > .05).sum()),
                                  "gt10": int((v > .10).sum()), "median": float(np.median(v)), "max": float(v.max())}


out = {"dataset": ds, "R": R, "point": {}, "resplit": {}, "counts": [], "condmiss": {}}
D = [load(ds, s) for s in range(5)]
t0 = time.time()
for name, f in PROC.items():
    out["point"][name] = []
    for s, d in enumerate(D):
        r = f(d, s, FULL(d))
        x = realised(r.exit_mask_, d["leaf_class"], d["leaf_test"], d["ref_test"], d["y_test"], r.class_eps_ or {})
        ex = r.exit_mask_[d["leaf_test"]]
        fin = np.where(ex, d["leaf_class"][d["leaf_test"]], d["ref_test"])
        out["point"][name].append({"share": x["share"], "miss": x["miss"], "cons": x["cons"], "excess": x["excess"], "start": getattr(r, "start_", getattr(r, "chosen_mode_", None)),
                                   "dF1_expert_slow": macro_f1(d["y_test"], fin) - macro_f1(d["y_test"], d["ref_test"]), **budgets_of(r),
                                   "identical_to_published": bool(np.array_equal(r.exit_mask_, d["mask_efficient"])),
                                   "eps": {str(k): v for k, v in (r.class_eps_ or {}).items()}})
for s, d in enumerate(D):
    nb = np.bincount(d["y_cal_b"], minlength=len(d["classes"]))
    out["counts"].append(nb.tolist())
out["classes"] = [str(c) for c in D[0]["classes"]]
# conditional miss budget
for eps in (0.002, 0.005, 0.01):
    rows = []
    for s, d in enumerate(D):
        class C(LeafRouter):
            def _risks_along_path(self, X_b, e_b, y_b=None, leaf_b=None):
                risks, ef = super()._risks_along_path(X_b, e_b, y_b, leaf_b)
                rate, n, ee = risks["miss"]
                nf = int((e_b != 0).sum())
                risks["miss"] = (rate * n / max(nf, 1), nf, ee)
                return risks, ef
        r = C(d["leaves"], d["leaf_class"], budgets={**B, "eps_miss": eps})
        r.fit_multistart_leaves(d["leaf_cal_a"], d["ref_cal_a"], d["y_cal_a"], d["leaf_cal_b"], d["ref_cal_b"], d["y_cal_b"], split_seed=s)
        ex = r.exit_mask_[d["leaf_test"]]
        fin = np.where(ex, d["leaf_class"][d["leaf_test"]], d["ref_test"])
        fl = d["ref_test"] != 0
        rows.append({"share": float(ex.mean()), "cond_miss": float((ex & (d["leaf_class"][d["leaf_test"]] == 0) & fl).sum() / fl.sum()),
                     "dF1": macro_f1(d["y_test"], fin) - macro_f1(d["y_test"], d["ref_test"]), "flagged_share": float(fl.mean())})
    out["condmiss"][str(eps)] = rows
print(ds, "point done", round(time.time() - t0), flush=True)

for s, d in enumerate(D):
    pool = tuple(np.concatenate([d[f"{q}_cal_b"], d[f"{q}_test"]]) for q in ("leaf", "ref", "y"))
    n = len(d["y_cal_b"])
    rng = np.random.default_rng(s)
    acc = {p: {"eval": [], "pool": []} for p in PROC}
    for rep in range(R):
        perm = rng.permutation(len(pool[0]))
        cal, ev = perm[:n], perm[n:]
        pc = tuple(q[cal] for q in pool)
        cb = None
        for p, f in PROC.items():
            r = f(d, s * 1000 + rep, pc)
            if p == "certa":
                cb = r.class_eps_
            acc[p]["eval"].append(judge(p, r, d, *(q[ev] for q in pool), cb))
            acc[p]["pool"].append(judge(p, r, d, *pool, cb))
    for p in PROC:
        out["resplit"].setdefault(p, []).append({k: summarise(v) for k, v in acc[p].items()})
    print(ds, s, round(time.time() - t0), {p: (round(out["resplit"][p][-1]["eval"]["share"], 3), out["resplit"][p][-1]["eval"]["v_own"]) for p in PROC}, flush=True)
    json.dump(out, open(f"analysis/revision2/cert_{ds}.json", "w"), indent=1, default=float)

if ds == "ciciiot2025":
    # contiguous blocks: every scenario's later period is cut into nb consecutive blocks; whole blocks go to calibration or evaluation
    out["blocks"] = {}
    for nb in (2, 4, 10, 20):
        rows = []
        for s, d in enumerate(D):
            pool = tuple(np.concatenate([d[f"{q}_cal_b"], d[f"{q}_test"]]) for q in ("leaf", "ref", "y"))
            pos, scen = (np.concatenate([d[f"{q}_cal_b"], d[f"{q}_test"]]) for q in ("pos", "scen"))
            blk = np.minimum((pos * nb).astype(int), nb - 1)
            key = scen.astype(np.int64) * nb + blk
            uk, inv = np.unique(key, return_inverse=True)
            rng = np.random.default_rng([s, nb])
            for rep in range(R):
                g = np.zeros(len(uk), dtype=bool)         # half of the blocks of every scenario, at random
                sc = uk // nb
                o = np.lexsort((rng.random(len(uk)), sc))
                first = np.r_[True, sc[o][1:] != sc[o][:-1]]
                rk = np.arange(len(o)) - np.maximum.accumulate(np.where(first, np.arange(len(o)), 0))
                size = np.bincount(np.searchsorted(np.unique(sc), sc))[np.searchsorted(np.unique(sc), sc[o])]
                half = size // 2 + (size % 2) * (rng.random(len(o)) < 0.5)
                g[o] = rk < half
                cal = g[inv]
                r = certa2(d, s * 1000 + rep, pool=tuple(q[cal] for q in pool))
                rows.append(judge("certa", r, d, *(q[~cal] for q in pool), r.class_eps_))
        out["blocks"][str(nb)] = summarise(rows)
        print("blocks", nb, out["blocks"][str(nb)], flush=True)
    json.dump(out, open(f"analysis/revision2/cert_{ds}.json", "w"), indent=1, default=float)
print(ds, "done", round(time.time() - t0))
