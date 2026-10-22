"""Pilot 3 (seed 0): class weighting and capacity of GBDT experts, decided on cal-A (never on test).

For every dataset, weighting in {balanced, none} and GBDT in {XGBoost, CatBoost, LightGBM}: fit with early
stopping on val, then trace macro-F1 on cal-A (same per-class cap as the test split, so the same class mix)
against the number of boosting rounds, together with the single-thread CPU cost of the truncated model.
This gives the performance-vs-inference-cost frontier of candidate experts. Test-split numbers are logged
for completeness only.
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from setup_env import ensure  # noqa: E402
PKG_VERSIONS = ensure(["catboost", "xgboost", "lightgbm", "threadpoolctl"])

import numpy as np  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from bench import set_runtime_threads, time_predict  # noqa: E402
from common import environment, log, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
import models as M  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "pilot5_config.json")))
SEED = 0


def t1(fn, X):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        set_runtime_threads(1)
        return time_predict(fn, X, n_single=20, n_batches=6)["us_per_flow_b1024_median"]


def staged(name, m, d, stages):
    """Return [(rounds, f1_cal_a, f1_test, us_per_flow)] for truncated versions of a fitted GBDT."""
    Xa, ya, Xt, yt = d["cal_a"]["X"], d["cal_a"]["y"], d["test"]["X"], d["test"]["y"]
    out = []
    if name.startswith("XGB"):
        b = m.m.get_booster()
        b.set_param({"device": "cpu"})
        best = int(m.m.best_iteration) + 1
        for it in sorted(set([s for s in stages if s < best] + [best])):
            b.set_param({"nthread": 4})
            pa = np.argmax(b.inplace_predict(Xa, iteration_range=(0, it)), 1)
            pt = np.argmax(b.inplace_predict(Xt, iteration_range=(0, it)), 1)
            b.set_param({"nthread": 1})
            us = t1(lambda X, it=it: np.argmax(b.inplace_predict(X, iteration_range=(0, it)), 1), Xt)
            out.append((it, f1_score(ya, pa, average="macro"), f1_score(yt, pt, average="macro"), us))
    elif name.startswith("CatBoost"):
        best = int(m.m.tree_count_)
        cl = m.classes_
        for it in sorted(set([s for s in stages if s < best] + [best])):
            pa = cl[np.argmax(m.m.predict(Xa, prediction_type="RawFormulaVal", ntree_end=it), 1)]
            pt = cl[np.argmax(m.m.predict(Xt, prediction_type="RawFormulaVal", ntree_end=it), 1)]
            us = t1(lambda X, it=it: np.argmax(m.m.predict(X, prediction_type="RawFormulaVal", ntree_end=it,
                                                            thread_count=1), 1), Xt)
            out.append((it, f1_score(ya, pa, average="macro"), f1_score(yt, pt, average="macro"), us))
    else:  # LightGBM
        best = int(m.m.best_iteration_ or m.m.n_estimators)
        for it in sorted(set([s for s in stages if s < best] + [best])):
            pa = np.argmax(m.m.predict_proba(Xa, num_iteration=it, num_threads=4), 1)
            pt = np.argmax(m.m.predict_proba(Xt, num_iteration=it, num_threads=4), 1)
            us = t1(lambda X, it=it: np.argmax(m.m.predict_proba(X, num_iteration=it, num_threads=1), 1), Xt)
            out.append((it, f1_score(ya, pa, average="macro"), f1_score(yt, pt, average="macro"), us))
    return [{"rounds": int(a), "f1_cal_a": float(b_), "f1_test": float(c), "us_per_flow": float(u)} for a, b_, c, u in out]


RES = {}


def run(ds, pool_mode, weightings):
    tag = f"{ds}_{pool_mode}"
    seed_everything(SEED)
    d = D.load(ds, SEED, CFG.get("caps"), pool_mode=pool_mode)
    K = len(d["classes"])
    res = RES.setdefault(tag, {"splits": D.summary(d)})
    log(tag, "loaded", res["splits"])
    for w in weightings:
        M.set_weighting(w)
        for name, spec in CFG["models"].items():
            key = f"{name}|{w}"
            try:
                log(tag, key, "fit start")
                cls = {"XGB": M.XGB, "CatBoost": M.CatBoost, "LightGBM": M.LGBM, "MLP": M.MLP}[spec["cls"]]
                t0 = time.time()
                m = cls(**spec.get("kw", {})).fit(d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"], K,
                                                   seed=SEED)
                tr = time.time() - t0
                if spec["cls"] == "MLP":
                    pa, pt = m.predict(d["cal_a"]["X"]), m.predict(d["test"]["X"])
                    res[key] = {"train_seconds": tr, "info": m.info,
                                "f1_cal_a": float(f1_score(d["cal_a"]["y"], pa, average="macro")),
                                "f1_test": float(f1_score(d["test"]["y"], pt, average="macro"))}
                else:
                    res[key] = {"train_seconds": tr, "complexity": m.complexity(),
                                "train_device": getattr(m, "train_device", None),
                                "curve": staged(spec["cls"], m, d, CFG["stages"])}
                log(tag, key, f"train={tr:.0f}s", res[key].get("curve", [res[key]])[-1])
            except Exception:
                res[key] = {"error": traceback.format_exc()}
                log(tag, key, "FAILED", traceback.format_exc()[-1500:])
            save_json(res, "pilot5", f"{tag}.json")


if __name__ == "__main__":
    save_json({**environment(), "packages": PKG_VERSIONS}, "pilot5", "environment.json")
    for w in CFG["weightings"]:
        for r in CFG["runs"]:
            try:
                run(r["dataset"], r.get("pool_mode", "native"), [w])
            except Exception:
                log(r, "FAILED", traceback.format_exc())
    log("done")
