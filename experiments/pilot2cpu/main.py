"""Pilot 2 (CPU-only kernel, seed 0).

Questions:
  Q1  Which expert gives near-top detection with cheap single-thread inference? Candidates are
      vector-leaf GBDTs (CatBoost multiclass: one oblivious tree per round with K-dim leaves;
      XGBoost multi_output_tree) against one-vs-all LightGBM.
  Q2  Exit rate / detection / CPU cost of the certified cascade on each expert, screener depth 16-24.
  Q3  CICIoMT2024: merged vector-disjoint pool vs official capture split (benign recognition).
  Q4  Reference CPU costs on the same machine: decision tree, MLP 256x256.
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

from bench import set_runtime_threads, time_predict  # noqa: E402
from cascade_eval import cascade_cpu_fn, evaluate_cascade, train_screener  # noqa: E402
from common import environment, log, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
from metrics import detection_report  # noqa: E402
import models as M  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "pilot2_config.json")))
SEED = CFG.get("seed", 0)


def timed_cpu(fn, X):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        set_runtime_threads(1)
        out = time_predict(fn, X, n_single=CFG.get("n_single", 200), n_batches=CFG.get("n_batches", 15))
    try:
        import torch
        torch.set_num_threads(os.cpu_count())
    except Exception:
        pass
    return out


def build(spec):
    cls = {"CatBoost": M.CatBoost, "XGB": M.XGB, "LightGBM": M.LGBM, "DT": M.DT, "MLP": M.MLP}[spec["cls"]]
    return cls(**spec.get("kw", {}))


def run(ds, pool_mode, cascade=True, models=None):
    tag = f"{ds}_{pool_mode}"
    seed_everything(SEED)
    d = D.load(ds, SEED, CFG.get("caps"), pool_mode=pool_mode)
    classes, benign = d["classes"], d["benign_index"]
    K = len(classes)
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xte, yte = d["test"]["X"], d["test"]["y"]
    out = {"splits": D.summary(d), "pool_mode": pool_mode, "models": {}, "cascades": {}}
    log(tag, out["splits"])
    fitted = {}
    for name, spec in CFG["models"].items():
        if models is not None and name not in models:
            continue
        try:
            t0 = time.time()
            m = build(spec).fit(Xtr, ytr, Xva, yva, K, seed=SEED)
            tr = time.time() - t0
            p = m.predict(Xte)
            rep = detection_report(yte, p, classes, benign_index=benign)
            tim = timed_cpu(m.cpu_predict_fn(), Xte)
            out["models"][name] = {"train_seconds": tr, "report": rep, "timing": tim, "size_bytes": m.size_bytes(),
                                   "complexity": m.complexity(), "info": getattr(m, "info", None)}
            fitted[name] = m
            log(tag, name, f"F1={rep['macro_f1']:.4f} benignF1={rep['per_class'][classes[benign]]['f1']:.3f} "
                           f"us/flow={tim['us_per_flow_b1024_median']:.2f} train={tr:.0f}s")
        except Exception:
            out["models"][name] = {"error": traceback.format_exc()}
            log(tag, name, "FAILED", traceback.format_exc()[-1500:])
        save_json(out, "pilot2", f"{tag}.json")
    if cascade:
        for ename in CFG["experts"]:
            if ename not in fitted:
                continue
            try:
                e = fitted[ename]
                yhat = {s: e.predict(d[s]["X"]) for s in ("cal_a", "cal_b", "test")}
                ytr_e = e.predict(Xtr)
                cpu_fn = e.cpu_predict_fn()
                for depth in CFG["depths"]:
                    tree = train_screener(Xtr, ytr_e, depth, min_leaf=CFG.get("min_leaf", 20), seed=SEED)
                    ev = evaluate_cascade(tree, e.predict, d, yhat, classes, benign, CFG["budgets"], order_mode="multi")
                    router = ev.pop("router")
                    ev["timing"] = timed_cpu(cascade_cpu_fn(router, cpu_fn), Xte)
                    ev["screener_timing"] = timed_cpu(tree.predict, Xte)
                    ev.pop("report_natural", None)
                    out["cascades"][f"{ename}_d{depth}"] = ev
                    log(tag, ename, depth, f"exit={ev['exit_rate']:.3f} F1={ev['report']['macro_f1']:.4f} "
                                           f"us/flow={ev['timing']['us_per_flow_b1024_median']:.2f} viol={ev['violations']}")
                    save_json(out, "pilot2", f"{tag}.json")
            except Exception:
                out["cascades"][ename] = {"error": traceback.format_exc()}
                log(tag, ename, "cascade FAILED", traceback.format_exc()[-1500:])
                save_json(out, "pilot2", f"{tag}.json")


if __name__ == "__main__":
    save_json({**environment(), "packages": PKG_VERSIONS}, "pilot2", "environment.json")
    for r in CFG["runs"]:
        try:
            run(r["dataset"], r.get("pool_mode", "native"), r.get("cascade", True), r.get("models"))
        except Exception:
            log(r, "FAILED", traceback.format_exc())
    log("done")
