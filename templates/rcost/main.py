"""Stage RC (GPU kernel, timing on its CPU): cost-matched baselines for the revision (Table 10).

For each dataset (seed 0): train a grid of one-vs-all XGBoost, vector-leaf XGBoost, LightGBM, CatBoost and random
forest configurations (GPU where supported), select per family on calibration split A, and time EVERY configuration
together with CERTA, its reference expert and the standalone screener in one interleaved single-thread benchmark
(lib/bench.py, batch 1 and batch 1024). The best LightGBM configuration is also timed with compiled inference
(Treelite 4.4 / TL2cgen; Treelite cannot read XGBoost 3.x models).
Outputs: /kaggle/working/<dataset>/seed0/rc_results.json
"""
import glob
import json
import os
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from setup_env import ensure  # noqa: E402
PKG_VERSIONS = ensure(["threadpoolctl", "xgboost", "lightgbm", "catboost"])

import numpy as np  # noqa: E402

from bench import bench_all  # noqa: E402
from common import environment, log, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
from metrics import detection_report  # noqa: E402
import models as M  # noqa: E402
import ours as O  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "rcost_config.json")))
M.set_weighting(CFG.get("weighting", "none"))


def find_one(p):
    h = sorted(glob.glob(p, recursive=True))
    return h[0] if h else None


def grid():
    g = CFG["grid"]
    for fam in ("XGBoost", "XGBvec"):
        for depth in g["depth"]:
            for n in g["rounds"]:
                for lr in g["lr"]:
                    yield fam, {"n_estimators": n, "lr": lr, "max_depth": depth, "early": 50}
    for depth in g["depth"]:
        for n in g["rounds"]:
            for lr in g["lr"]:
                yield "LightGBM", {"n_estimators": n, "lr": lr, "num_leaves": min(2 ** depth, 255), "early": 50}
                yield "CatBoost", {"iterations": n, "lr": lr, "depth": depth, "early": 50}
    for n in g["rf_trees"]:
        for depth in g["rf_depth"]:
            yield "RandomForest", {"n_estimators": n, "max_depth": depth}


def make(fam, kw):
    if fam == "XGBvec":
        return M.XGB(multi_strategy="multi_output_tree", **kw)
    return {"XGBoost": M.XGB, "LightGBM": M.LGBM, "CatBoost": M.CatBoost, "RandomForest": M.RF}[fam](**kw)


def compiled_lgbm(model, workdir):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "treelite==4.4.1", "tl2cgen==1.0.0"], check=False)
    import tl2cgen
    import treelite
    tm = treelite.frontend.from_lightgbm(model.m.booster_)
    lib = os.path.join(workdir, "lgbm_compiled.so")
    tl2cgen.export_lib(tm, toolchain="gcc", libpath=lib, params={"parallel_comp": 8}, nthread=1)
    pr = tl2cgen.Predictor(lib, nthread=1)

    def f(X):
        return pr.predict(tl2cgen.DMatrix(np.asarray(X, dtype=np.float32))).reshape(len(X), -1).argmax(1)
    return f


def run_dataset(ds, pool_mode):
    seed = 0
    seed_everything(seed)
    d = D.load(ds, seed, None, pool_mode=pool_mode)
    classes, benign, K = d["classes"], d["benign_index"], len(d["classes"])
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xa, ya, Xte, yte = d["cal_a"]["X"], d["cal_a"]["y"], d["test"]["X"], d["test"]["y"]
    fns, info = {}, {}
    # CERTA and its parts, from stage O (same artefacts as the published timing)
    p = find_one(f"/kaggle/input/**/{ds}/seed{seed}/ours/screener.pkl")
    base = os.path.dirname(p)
    tree = O.load(p)
    router = O.load(os.path.join(base, "router_certified.pkl"))
    spec = O.load(os.path.join(base, "spec_certified.pkl"))
    import pickle
    with open(find_one(f"/kaggle/input/**/{ds}/seed{seed}/models/XGBvec.pkl"), "rb") as fh:
        expert = pickle.load(fh)
    fns["CERTA"] = O.cascade_cpu_fn(router, tree, spec.cpu_predict_fn())
    fns["expert"] = expert.cpu_predict_fn()
    fns["screener_only"] = tree.predict
    for k, m in (("CERTA", None), ("expert", expert)):
        pred = fns[k](Xte) if m is None else m.predict(Xte)
        info[k] = {"family": k, "macro_f1_test": detection_report(yte, pred, classes, benign_index=benign)["macro_f1"]}
    best_lgbm = None
    for fam, kw in grid():
        name = f"{fam}|" + ",".join(f"{a}={b}" for a, b in kw.items())
        try:
            t0 = time.time()
            m = make(fam, kw)
            m.fit(Xtr, ytr, Xva, yva, K, seed=seed)
            fa = detection_report(ya, m.predict(Xa), classes, benign_index=benign)["macro_f1"]
            ft = detection_report(yte, m.predict(Xte), classes, benign_index=benign)["macro_f1"]
            if hasattr(m, "to_cpu"):
                m.to_cpu()
            fns[name] = m.cpu_predict_fn()
            info[name] = {"family": fam, "config": kw, "macro_f1_cal_a": fa, "macro_f1_test": ft,
                          "train_seconds": time.time() - t0, "size_bytes": int(m.size_bytes()), "complexity": m.complexity()}
            if fam == "LightGBM" and (best_lgbm is None or fa > best_lgbm[0]):
                best_lgbm = (fa, name, m)
            log(ds, name, f"A={fa:.4f} test={ft:.4f}")
        except Exception:
            info[name] = {"family": fam, "config": kw, "error": traceback.format_exc()[-1500:]}
            log(ds, name, "FAILED", traceback.format_exc()[-800:])
    if best_lgbm is not None:
        try:
            fns["LightGBM-compiled|" + best_lgbm[1]] = compiled_lgbm(best_lgbm[2], os.path.join(os.environ.get("KR_OUT", "/kaggle/working" if os.path.isdir("/kaggle/working") else "out"), ds))
            info["LightGBM-compiled|" + best_lgbm[1]] = {**info[best_lgbm[1]], "family": "LightGBM-compiled"}
        except Exception:
            log(ds, "treelite FAILED", traceback.format_exc()[-1500:])
    save_json({"configs": info}, ds, "seed0", "rc_results.json")
    b = CFG.get("bench", {"rounds": 3, "n_single": 300, "n_batches": 21})
    timing = bench_all(fns, Xte, rounds=b["rounds"], n_single=b["n_single"], n_batches=b["n_batches"], seed=seed, log=log)
    for k, v in timing.items():
        info.setdefault(k, {})["timing"] = v
    save_json({"environment": environment(), "packages": PKG_VERSIONS, "configs": info}, ds, "seed0", "rc_results.json")


if __name__ == "__main__":
    for ds, pm in CFG["datasets"].items():
        try:
            run_dataset(ds, pm)
        except Exception:
            log(ds, "FAILED", traceback.format_exc())
    log("done")
