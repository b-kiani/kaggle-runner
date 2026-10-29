"""sim1: export compact arrays (labels, expert predictions at several boosting truncations, distilled
screener leaves) for offline development of the exit-certification procedure, plus single-thread cost
calibration of experts (full batches and deferred subsets) and screeners. Seed 0, calibration splits and
test (test arrays are used only to estimate cost/exit behaviour of candidate procedures, never to tune them
for the paper's final numbers, which come from fresh seeds of the final runs)."""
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
from common import environment, log, out_dir, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
import models as M  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "sim1_config.json")))
SEED = 0
M.set_weighting("none")
SPL = ("cal_a", "cal_b", "test")


def bulk(booster, X, T, dev="cuda"):
    try:
        booster.set_param({"device": dev})
        return np.asarray(booster.inplace_predict(np.asarray(X, np.float32), iteration_range=(0, T)))
    except Exception:
        booster.set_param({"device": "cpu", "nthread": os.cpu_count() or 1})
        return np.asarray(booster.inplace_predict(np.asarray(X, np.float32), iteration_range=(0, T)))


def t1(fn, X, nb=8, ns=20):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        set_runtime_threads(1)
        return time_predict(fn, X, n_single=ns, n_batches=nb)["us_per_flow_b1024_median"]


def subset_cost(fn, X, m, reps=30, seed=0):
    """median single-thread time (us) of one call on m flows (deferred-subset model)."""
    from threadpoolctl import threadpool_limits
    rng = np.random.default_rng(seed)
    ts = []
    with threadpool_limits(1):
        set_runtime_threads(1)
        for _ in range(reps):
            idx = rng.choice(len(X), m, replace=False)
            Xs = np.ascontiguousarray(X[idx])
            t0 = time.perf_counter()
            fn(Xs)
            ts.append((time.perf_counter() - t0) * 1e6)
    return float(np.median(ts))


def leaf_index(tree, X):
    t = tree.tree_
    leaves = np.flatnonzero(t.children_left == -1)
    pos = np.full(t.node_count, -1, np.int64)
    pos[leaves] = np.arange(len(leaves))
    li = pos[tree.apply(X)]
    lc = tree.classes_[np.argmax(t.value[leaves, 0, :], axis=1)].astype(np.int16)
    return li, lc, len(leaves)


def run(ds, pool_mode):
    seed_everything(SEED)
    d = D.load(ds, SEED, None, pool_mode=pool_mode)
    K = len(d["classes"])
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    info = {"splits": D.summary(d), "classes": d["classes"], "benign_index": d["benign_index"], "experts": {}}
    base = {f"y_{s}": d[s]["y"].astype(np.int8) for s in SPL}
    base.update({f"c_{s}": d[s]["count"].astype(np.int32) for s in ("cal_b", "test")})
    np.savez_compressed(os.path.join(out_dir("sim1", ds), "labels.npz"), **base)
    Xte = d["test"]["X"]
    for ename, kw in CFG["experts"].items():
        try:
            t0 = time.time()
            m = M.XGB(**kw).fit(Xtr, ytr, Xva, yva, K, seed=SEED)
            b = m.m.get_booster()
            best = int(m.m.best_iteration) + 1
            ei = {"train_seconds": time.time() - t0, "train_device": m.train_device, "best": best, "curve": []}
            log(ds, ename, "best", best, f"{ei['train_seconds']:.0f}s")
            Ts = sorted(set([t for t in CFG["truncations"] if t < best] + [best]))
            arr = {}
            preds_train = {}
            bc = b.copy()
            for T in Ts:
                row = {"T": T}
                for s in SPL:
                    p = bulk(bc, d[s]["X"], T).argmax(1).astype(np.int8)
                    arr[f"e{T}_{s}"] = p
                    row[f"f1_{s}"] = float(f1_score(d[s]["y"], p, average="macro"))
                # single-thread cost: full batch and deferred subsets
                b1 = b.copy()
                b1.set_param({"nthread": 1, "device": "cpu"})
                fn = (lambda X, b1=b1, T=T: b1.inplace_predict(X, iteration_range=(0, T)).argmax(1))
                row["us_b1024"] = t1(fn, Xte)
                row["subset_us"] = {str(mm): subset_cost(fn, Xte, mm) for mm in CFG["subset_sizes"]}
                ei["curve"].append(row)
                log(ds, ename, row)
            for sc in CFG["screeners"]:
                T = best if sc["T"] == "best" else int(sc["T"])
                if T > best:
                    continue
                tag = f"T{'best' if sc['T'] == 'best' else T}_d{sc['depth']}_ml{sc['min_leaf']}"
                if T not in preds_train:
                    preds_train[T] = bulk(bc, Xtr, T).argmax(1)
                t0 = time.time()
                tree = train_screener(Xtr, preds_train[T], sc["depth"], min_leaf=sc["min_leaf"], seed=SEED)
                fit_s = time.time() - t0
                for s in SPL:
                    li, lc, nl = leaf_index(tree, d[s]["X"])
                    arr[f"leaf_{tag}_{s}"] = li.astype(np.uint16 if nl < 65535 else np.int32)
                arr[f"lc_{tag}"] = lc
                ei.setdefault("screeners", {})[tag] = {"T": T, "leaves": int(nl), "depth": int(tree.get_depth()),
                                                       "fit_seconds": fit_s,
                                                       "us_b1024_apply": t1(tree.apply, Xte),
                                                       "us_b1024_predict": t1(tree.predict, Xte)}
                log(ds, ename, tag, ei["screeners"][tag])
            np.savez_compressed(os.path.join(out_dir("sim1", ds), f"{ename}.npz"), **arr)
            info["experts"][ename] = ei
        except Exception:
            info["experts"][ename] = {"error": traceback.format_exc()}
            log(ds, ename, "FAILED", traceback.format_exc()[-2000:])
        save_json(info, "sim1", ds, "info.json")


if __name__ == "__main__":
    save_json({**environment(), "packages": PKG_VERSIONS}, "sim1", "environment.json")
    for r in CFG["runs"]:
        try:
            run(r["dataset"], r.get("pool_mode", "native"))
        except Exception:
            log(r, "FAILED", traceback.format_exc())
    log("done")
