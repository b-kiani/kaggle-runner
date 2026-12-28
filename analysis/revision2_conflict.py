"""Revision 2: CERTA with label-conflicting vectors kept (rcf-<ds>), on unique vectors and on raw rows.

raw rows: every calibration-B / test vector is expanded to the raw rows that carry it, each with its own label (for CIC IIoT
2025 plus the later-period rows whose vector already occurs in the training period), and the rows are split at random into
calibration and evaluation halves. usage: python3 analysis/revision2_conflict.py ds [R_unique] [R_rows]"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, "analysis")
from r2lib import ROOT, certa2, load, macro_f1, realised  # noqa: E402

ds = sys.argv[1]
Ru, Rr = int(sys.argv[2]) if len(sys.argv) > 2 else 100, int(sys.argv[3]) if len(sys.argv) > 3 else 20


def bud(e):
    v = np.array(list(e.values()))
    return {"classes": len(v), "at_1pct": int((v <= .01 + 1e-12).sum()), "gt5": int((v > .05).sum()), "gt10": int((v > .1).sum()), "median": float(np.median(v))}


def expand(d, sp):
    f, l, n = d[f"rowflow_{sp}"], d[f"rowlabel_{sp}"].astype(np.int64), d[f"rown_{sp}"]
    r = np.repeat(np.arange(len(f)), n)
    return d[f"leaf_{sp}"][f[r]], d[f"ref_{sp}"][f[r]], l[r], d[f"spec_{sp}"][f[r]], d[f"conf_{sp}"][f[r]]


out = {}
for mode in ("removed", "majority", "class"):
    rows = []
    for s in range(5):
        if not os.path.exists(f"{ROOT}/rcf-{ds}/run/kaggle_output/{ds}-{mode}/seed{s}/leaves.npz"):
            continue
        d = load(ds, s, exp=f"rcf-{ds}", sub=f"{ds}-{mode}")
        lc = d["leaf_class"]
        r = certa2(d, s)
        lt, et, yt = d["leaf_test"], d["ref_test"], d["y_test"]
        x = realised(r.exit_mask_, lc, lt, et, yt, r.class_eps_)
        ex = r.exit_mask_[lt]
        same = bool(np.array_equal(r.exit_mask_, d["mask_efficient"]))
        fin = np.where(ex, lc[lt], d["spec_test"])
        cf = d["conf_test"]
        o = {"seed": s, "identical_to_kernel": same, "n_test": len(yt), "n_cal_b": len(d["y_cal_b"]), "conflicting_share_test": float(cf.mean()),
             "share": x["share"], "cons": x["cons"], "miss": x["miss"], "excess": x["excess"], "f1_expert": macro_f1(yt, et), "f1_certa": macro_f1(yt, fin),
             "f1_fast_expert": macro_f1(yt, np.where(ex, lc[lt], et)),
             "share_on_conflicting": float(ex[cf].mean()) if cf.any() else None, "expert_acc_on_conflicting": float((et == yt)[cf].mean()) if cf.any() else None, **bud(r.class_eps_)}
        # like-for-like F1 on the non-conflicting test vectors
        o["f1_certa_nonconf"] = macro_f1(yt[~cf], fin[~cf])
        o["f1_expert_nonconf"] = macro_f1(yt[~cf], et[~cf])
        # re-split validation on unique vectors
        pool = tuple(np.concatenate([d[f"{q}_cal_b"], d[f"{q}_test"]]) for q in ("leaf", "ref", "y"))
        rng, v = np.random.default_rng(s), []
        n = len(d["y_cal_b"])
        for rep in range(Ru):
            p = rng.permutation(len(pool[0]))
            q = certa2(d, s * 1000 + rep, pool=tuple(a[p[:n]] for a in pool))
            z = realised(q.exit_mask_, lc, *(a[p[n:]] for a in pool), q.class_eps_)
            v.append(z["miss"] > .001 or z["cons"] > .01 or z["excess"] > 0)
        o["viol"] = float(np.mean(v))
        # raw rows
        if mode != "class":
            parts = [expand(d, "cal_b"), expand(d, "test")]
            if "ov_leaf" in d:
                k = np.repeat(np.arange(len(d["ov_rowflow"])), d["ov_rown"])
                f = d["ov_rowflow"][k]
                parts.append((d["ov_leaf"].astype(np.int64)[f], d["ov_ref"].astype(np.int64)[f], d["ov_rowlabel"].astype(np.int64)[k],
                              d["ov_spec"].astype(np.int64)[f], np.ones(len(f), dtype=bool)))
            L, E, Y, S, C = (np.concatenate(t) for t in zip(*parts))
            y1 = realised(r.exit_mask_, lc, L, E, Y, r.class_eps_)
            o["rows"] = {"n": len(L), "conflicting_rows": float(C.mean()), "unique_certificate": {k: y1[k] for k in ("share", "cons", "miss", "excess")},
                         "f1_expert": macro_f1(Y, E), "f1_certa": macro_f1(Y, np.where(r.exit_mask_[L], lc[L], S))}
            zz = []
            for rep in range(Rr):
                m = np.random.default_rng([s, rep, 3]).random(len(L)) < 0.5
                q = certa2(d, s * 1000 + rep, pool=(L[m], E[m], Y[m]))
                e = ~m
                z = realised(q.exit_mask_, lc, L[e], E[e], Y[e], q.class_eps_)
                fl = E[e] != 0
                xx = q.exit_mask_[L[e]]
                cm = float((xx & (lc[L[e]] == 0) & fl).sum() / max(fl.sum(), 1))
                zz.append({"share": z["share"], "cons": z["cons"], "miss": z["miss"], "cond_miss": cm, "viol": z["miss"] > .001 or z["cons"] > .01 or z["excess"] > 0 or cm > .002,
                           "f1_certa": macro_f1(Y[e], np.where(xx, lc[L[e]], S[e])), "share_conf": float(xx[C[e]].mean()) if C[e].any() else np.nan, **bud(q.class_eps_)})
            o["rows"]["row_certificate"] = {k: float(np.nanmean([a[k] for a in zz])) for k in zz[0]}
        rows.append(o)
        print(ds, mode, s, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o.items() if k != "rows"}, flush=True)
        if "rows" in o:
            print("      rows", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in o["rows"].items()}, flush=True)
    out[mode] = rows
    json.dump(out, open(f"analysis/revision2/conflict_{ds}.json", "w"), indent=1, default=float)
