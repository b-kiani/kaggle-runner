"""Pilot 7 (seed 0): specialist expert for deferred traffic (cascade principle of Viola-Jones: later stages
are trained on what earlier stages pass on). Reference expert f_R (vector-leaf XGBoost, early-stopped) ->
screener distilled from f_R -> exit set certified against f_R (Amendment-3 procedure) -> specialist f_D
trained only on the training flows the certified screener defers. Decisions use calibration split A;
test numbers are logged for the record only.

Per dataset: f_R alone; cascade with f_R on deferred flows; cascade with f_D (frontier over boosting rounds:
cal-A / test macro-F1, single-thread cost of the specialist on full batches and on deferred subsets, cost of
the whole cascade at batch 1024)."""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from setup_env import ensure  # noqa: E402
PKG_VERSIONS = ensure(["xgboost", "threadpoolctl"])

import numpy as np  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from bench import set_runtime_threads, time_predict  # noqa: E402
from cascade_eval import train_screener  # noqa: E402
from certified import CertifiedRouter  # noqa: E402
from common import environment, log, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
import models as M  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "pilot7_config.json")))
SEED = 0
M.set_weighting("none")
SPL = ("cal_a", "cal_b", "test")


def booster_fn(b, T, classes=None, base=None):
    b1 = b.copy()
    b1.set_param({"nthread": 1, "device": "cpu"})

    def f(X):
        p = np.argmax(b1.inplace_predict(X, iteration_range=(0, T), predict_type="margin"), axis=1)
        return p if classes is None else classes[p]
    return f


def bulk(b, X, T):
    try:
        b.set_param({"device": "cuda"})
        out = b.inplace_predict(np.asarray(X, np.float32), iteration_range=(0, T), predict_type="margin")
    except Exception:
        b.set_param({"device": "cpu", "nthread": os.cpu_count() or 1})
        out = b.inplace_predict(np.asarray(X, np.float32), iteration_range=(0, T), predict_type="margin")
    return np.argmax(np.asarray(out), axis=1)


def t1(fn, X, nb=10, ns=30):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        set_runtime_threads(1)
        r = time_predict(fn, X, n_single=ns, n_batches=nb)
    return {"us_b1024": r["us_per_flow_b1024_median"], "b1_us": r["latency_us_b1_median"]}


def subset_cost(fn, X, m, reps=25, seed=0):
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(seed)
    ts = []
    with threadpool_limits(1):
        set_runtime_threads(1)
        for _ in range(reps):
            Xs = np.ascontiguousarray(X[rng.choice(len(X), min(m, len(X)), replace=False)])
            t0 = time.perf_counter()
            fn(Xs)
            ts.append((time.perf_counter() - t0) * 1e6)
    return float(np.median(ts))


def cascade_fn(router, tree, fn_def):
    mask, lc = router.exit_mask_, router.leaf_class_

    def f(X):
        leaf = tree.apply(X)
        ex = mask[leaf]
        out = lc[leaf].copy()
        dd = ~ex
        if dd.any():
            out[dd] = fn_def(X[dd])
        return out
    return f


def run(ds, pool_mode):
    tag = f"{ds}_{pool_mode}"
    seed_everything(SEED)
    d = D.load(ds, SEED, None, pool_mode=pool_mode)
    classes, benign = d["classes"], d["benign_index"]
    K = len(classes)
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xte, yte = d["test"]["X"], d["test"]["y"]
    res = {"splits": D.summary(d)}
    B = CFG["budgets"]
    # ---------------------------------------------------------------- reference expert
    t0 = time.time()
    R = M.XGB(**CFG["reference"]).fit(Xtr, ytr, Xva, yva, K, seed=SEED)
    bR = R.m.get_booster()
    TR = int(R.m.best_iteration) + 1
    eR = {s: bulk(bR, d[s]["X"], TR) for s in ("train",) + SPL}
    fnR = booster_fn(bR, TR)
    res["reference"] = {"rounds": TR, "train_seconds": time.time() - t0,
                        **{f"f1_{s}": float(f1_score(d[s]["y"], eR[s], average="macro")) for s in SPL},
                        **t1(fnR, Xte)}
    log(tag, "reference", res["reference"])
    save_json(res, "pilot7", f"{tag}.json")
    # ---------------------------------------------------------------- screener + certification against f_R
    sc = CFG["screener"]
    tree = train_screener(Xtr, eR["train"], sc["depth"], min_leaf=sc["min_leaf"], seed=SEED)
    leaves = {s: tree.apply(d[s]["X"]) for s in ("train", "val") + SPL}
    r = CertifiedRouter(tree, benign_index=benign, **B)
    r.fit_multistart_leaves(leaves["cal_a"], eR["cal_a"], d["cal_a"]["y"], leaves["cal_b"], eR["cal_b"], d["cal_b"]["y"])
    ex = {s: r.exit_mask_[leaves[s]] for s in leaves}
    lp = {s: r.leaf_class_[leaves[s]] for s in leaves}
    res["screener"] = {"leaves": int(tree.get_n_leaves()), "chosen": r.chosen_mode_, "multistart": r.multistart_info_,
                       **{f"exit_{s}": float(ex[s].mean()) for s in leaves}, **t1(tree.apply, Xte)}
    base_casc = {s: np.where(ex[s], lp[s], eR[s]) for s in SPL}
    res["cascade_reference"] = {**{f"f1_{s}": float(f1_score(d[s]["y"], base_casc[s], average="macro")) for s in SPL},
                                **t1(cascade_fn(r, tree, fnR), Xte)}
    log(tag, "screener", res["screener"], "cascade with f_R", res["cascade_reference"])
    save_json(res, "pilot7", f"{tag}.json")
    # ---------------------------------------------------------------- specialists on deferred training flows
    dtr, dva = ~ex["train"], ~ex["val"]
    cls, cnt = np.unique(ytr[dtr], return_counts=True)
    keep = cls[cnt >= CFG.get("min_class_flows", 2)]
    remap = np.full(K, -1)
    remap[keep] = np.arange(len(keep))
    mtr = dtr & (remap[ytr] >= 0)
    mva = dva & (remap[yva] >= 0)
    res["deferred"] = {"train_flows": int(mtr.sum()), "val_flows": int(mva.sum()), "classes": int(len(keep)),
                       "classes_dropped": [classes[k] for k in range(K) if remap[k] < 0]}
    log(tag, "deferred training data", res["deferred"])
    res["specialists"] = {}
    for sname, kw in CFG["specialists"].items():
        try:
            t0 = time.time()
            S_ = M.XGB(**kw).fit(Xtr[mtr], remap[ytr[mtr]], Xva[mva], remap[yva[mva]], len(keep), seed=SEED)
            bS = S_.m.get_booster()
            best = int(S_.m.best_iteration) + 1
            info = {"best": best, "train_seconds": time.time() - t0, "curve": []}
            Ts = sorted(set([t for t in CFG["stages"] if t < best] + [best]))
            nd = {s: int((~ex[s]).sum()) for s in SPL}
            for T in Ts:
                row = {"T": T}
                for s in SPL:
                    pred = base_casc[s].copy()
                    dd = ~ex[s]
                    if dd.any():
                        pred[dd] = keep[bulk(bS, d[s]["X"][dd], T)]
                    row[f"f1_{s}"] = float(f1_score(d[s]["y"], pred, average="macro"))
                    row[f"deferred_acc_{s}"] = float(np.mean(pred[dd] == d[s]["y"][dd])) if dd.any() else None
                fnS = booster_fn(bS, T, keep)
                row["specialist"] = t1(fnS, Xte, nb=6, ns=10)
                row["specialist_subset_us"] = {str(m): subset_cost(fnS, Xte[~ex["test"]], m) for m in (64, 128, 256)}
                row["cascade"] = t1(cascade_fn(r, tree, fnS), Xte, nb=10, ns=20)
                info["curve"].append(row)
                log(tag, sname, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
            # reference on deferred cal-A/test flows, for comparison
            info["reference_deferred_acc"] = {s: float(np.mean(eR[s][~ex[s]] == d[s]["y"][~ex[s]])) for s in SPL}
            res["specialists"][sname] = info
        except Exception:
            res["specialists"][sname] = {"error": traceback.format_exc()}
            log(tag, sname, "FAILED", traceback.format_exc()[-2000:])
        save_json(res, "pilot7", f"{tag}.json")


if __name__ == "__main__":
    save_json({**environment(), "packages": PKG_VERSIONS}, "pilot7", "environment.json")
    for rr in CFG["runs"]:
        try:
            run(rr["dataset"], rr.get("pool_mode", "native"))
        except Exception:
            log(rr, "FAILED", traceback.format_exc())
    log("done")
