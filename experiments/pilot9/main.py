"""Pilot 9 (seed 0): as pilot 8, with the reference expert chosen by rule D2 (cal-A best vector-leaf
GBDT within 15 us/flow, truncated if needed) -> screener distilled from f_R -> exit set certified against f_R (current
procedure). Slow-path candidates (vector-leaf XGBoost, lr 0.2):
  scratch      trained only on deferred training flows (classes present);
  warm<T0>     the first T0 rounds of f_R, then boosting continued on the deferred training flows;
  weighted<w>  trained on all training flows, exited flows down-weighted to w.
For every candidate: cal-A / test macro-F1 of the cascade along the boosting rounds, single-thread cost of the
slow path (full batch, deferred subsets) and of the whole cascade. Decisions on cal-A only."""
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
import xgboost as xgb  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from bench import set_runtime_threads, time_predict  # noqa: E402
from common import environment, log, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
import models as M  # noqa: E402
import ours as O  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "pilot9_config.json")))
SEED = 0
M.set_weighting("none")
SPL = ("cal_a", "cal_b", "test")


def params(K, lr, depth):
    return {"objective": "multi:softprob", "num_class": K, "tree_method": "hist", "device": "cuda",
            "multi_strategy": "multi_output_tree", "max_depth": depth, "eta": lr, "eval_metric": "mlogloss",
            "seed": SEED, "max_bin": 256}


def margins(b, X, rng_):
    try:
        b.set_param({"device": "cuda"})
        return np.asarray(b.inplace_predict(np.asarray(X, np.float32), iteration_range=rng_, predict_type="margin"))
    except Exception:
        b.set_param({"device": "cpu", "nthread": os.cpu_count() or 1})
        return np.asarray(b.inplace_predict(np.asarray(X, np.float32), iteration_range=rng_, predict_type="margin"))


def cpu_fn(b, T, keep=None):
    b1 = b.copy()
    b1.set_param({"nthread": 1, "device": "cpu"})

    def f(X):
        p = np.argmax(b1.inplace_predict(X, iteration_range=(0, T), predict_type="margin"), axis=1)
        return p if keep is None else keep[p]
    return f


def t1(fn, X, nb=8, ns=20):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        set_runtime_threads(1)
        r = time_predict(fn, X, n_single=ns, n_batches=nb)
    return {"us_b1024": r["us_per_flow_b1024_median"], "b1_us": r["latency_us_b1_median"]}


def subset_cost(fn, X, m, reps=20, seed=0):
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


def run(ds, pool_mode):
    tag = f"{ds}_{pool_mode}"
    seed_everything(SEED)
    d = D.load(ds, SEED, None, pool_mode=pool_mode)
    classes, benign = d["classes"], d["benign_index"]
    K = len(classes)
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xte = d["test"]["X"]
    res = {"splits": D.summary(d)}
    t0 = time.time()
    R = M.XGB(**CFG["references"][ds], multi_strategy="multi_output_tree").fit(Xtr, ytr, Xva, yva, K, seed=SEED)
    bR = R.m.get_booster()
    TR = int(R.m.best_iteration) + 1
    yref = {s: np.argmax(margins(bR, d[s]["X"], (0, TR)), 1) for s in ("train", "val") + SPL}
    res["reference"] = {"rounds": TR, "train_seconds": time.time() - t0,
                        **{f"f1_{s}": float(f1_score(d[s]["y"], yref[s], average="macro")) for s in SPL}}
    log(tag, "reference", res["reference"])
    tree = O.fit_screener(Xtr, yref["train"], CFG["screener"]["depth"], CFG["screener"]["min_leaf"], SEED)
    leaves = {s: tree.apply(d[s]["X"]) for s in ("train", "val") + SPL}
    y = {s: d[s]["y"] for s in ("train", "val") + SPL}
    r, cres = O.certify(tree, leaves, yref, y, benign, CFG["budgets"], seed=SEED)
    ex = {s: r.exit_mask_[leaves[s]] for s in leaves}
    lp = {s: r.leaf_class_[leaves[s]] for s in leaves}
    res["screener"] = {"leaves": int(tree.get_n_leaves()), "chosen": r.chosen_mode_,
                       **{f"exit_{s}": float(ex[s].mean()) for s in leaves}}
    log(tag, "screener", res["screener"])
    save_json(res, "pilot9", f"{tag}.json")
    dtr, dva = ~ex["train"], ~ex["val"]
    lr, depth = CFG["lr"], CFG["max_depth"]
    res["variants"] = {}
    for vname, v in CFG["variants"].items():
        try:
            t0 = time.time()
            keep = None
            base_rounds = 0
            if v["kind"] == "scratch":
                cls, cnt = np.unique(ytr[dtr], return_counts=True)
                keep = cls[cnt >= 2]
                remap = np.full(K, -1)
                remap[keep] = np.arange(len(keep))
                mtr, mva = dtr & (remap[ytr] >= 0), dva & (remap[yva] >= 0)
                dtrain = xgb.DMatrix(Xtr[mtr], label=remap[ytr[mtr]])
                dval = xgb.DMatrix(Xva[mva], label=remap[yva[mva]])
                b = xgb.train(params(len(keep), lr, depth), dtrain, num_boost_round=3000, evals=[(dval, "val")],
                              early_stopping_rounds=50, verbose_eval=False)
            elif v["kind"] == "warm":
                base_rounds = min(int(v["prefix"]), TR)
                prefix = bR[0:base_rounds]
                dtrain = xgb.DMatrix(Xtr[dtr], label=ytr[dtr])
                dval = xgb.DMatrix(Xva[dva], label=yva[dva])
                b = xgb.train(params(K, lr, depth), dtrain, num_boost_round=3000, evals=[(dval, "val")],
                              early_stopping_rounds=50, verbose_eval=False, xgb_model=prefix)
            else:
                w = np.where(dtr, 1.0, float(v["w_exit"]))
                wv = np.where(dva, 1.0, float(v["w_exit"]))
                dtrain = xgb.DMatrix(Xtr, label=ytr, weight=w)
                dval = xgb.DMatrix(Xva, label=yva, weight=wv)
                b = xgb.train(params(K, lr, depth), dtrain, num_boost_round=3000, evals=[(dval, "val")],
                              early_stopping_rounds=50, verbose_eval=False)
            best = int(b.best_iteration) + 1
            info = {"best_total_rounds": best, "base_rounds": base_rounds, "train_seconds": time.time() - t0, "curve": []}
            Ts = sorted(set([base_rounds + t for t in CFG["stages"] if base_rounds + t < best] + [best]))
            for T in Ts:
                row = {"T_total": T}
                for s in SPL:
                    pred = np.where(ex[s], lp[s], yref[s])
                    dd = ~ex[s]
                    if dd.any():
                        pp = np.argmax(margins(b, d[s]["X"][dd], (0, T)), 1)
                        pred[dd] = pp if keep is None else keep[pp]
                    row[f"f1_{s}"] = float(f1_score(d[s]["y"], pred, average="macro"))
                    row[f"deferred_acc_{s}"] = float(np.mean(pred[dd] == d[s]["y"][dd])) if dd.any() else None
                fn = cpu_fn(b, T, keep)
                row["slow"] = t1(fn, Xte, nb=6, ns=10)
                row["slow_subset_us"] = {str(m): subset_cost(fn, Xte[~ex["test"]], m) for m in (128, 256)}
                row["cascade"] = t1(O.cascade_cpu_fn(r, tree, fn), Xte, nb=10, ns=20)
                info["curve"].append(row)
                log(tag, vname, {k: (round(v_, 4) if isinstance(v_, float) else v_) for k, v_ in row.items()})
            info["reference_deferred_acc"] = {s: float(np.mean(yref[s][~ex[s]] == d[s]["y"][~ex[s]])) for s in SPL}
            res["variants"][vname] = info
        except Exception:
            res["variants"][vname] = {"error": traceback.format_exc()}
            log(tag, vname, "FAILED", traceback.format_exc()[-2000:])
        save_json(res, "pilot9", f"{tag}.json")


if __name__ == "__main__":
    save_json({**environment(), "packages": PKG_VERSIONS}, "pilot9", "environment.json")
    for rr in CFG["runs"]:
        try:
            run(rr["dataset"], rr.get("pool_mode", "native"))
        except Exception:
            log(rr, "FAILED", traceback.format_exc())
    log("done")
