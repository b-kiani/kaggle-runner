"""Pilot 6 (seed 0, no class weighting): choose the expert and the screener of the proposed detector on
calibration data only (cal-A for the expert, cal-B exit shares for the screener; test numbers logged only).

Experts: vector-leaf XGBoost with capped rounds (d in {8,10}, lr in {0.1,0.2,0.3}); for each, the cal-A
macro-F1 / single-thread cost frontier. Cascades: the two best experts (cal-A macro-F1 at <= 15 us/flow and
the best overall) x screener depth {20, 30} x min_leaf {5, 20}. References on the same machine: MLP and
the early-exit DNN (fully trained), decision tree.
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from setup_env import ensure  # noqa: E402
PKG_VERSIONS = ensure(["xgboost", "threadpoolctl", "pymoo"])

import numpy as np  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from bench import set_runtime_threads, time_predict  # noqa: E402
from cascade_eval import cascade_cpu_fn, evaluate_cascade, train_screener  # noqa: E402
from common import environment, log, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
import models as M  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "pilot6_config.json")))
SEED = 0
M.set_weighting("none")


def t1(fn, X, nb=8):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        set_runtime_threads(1)
        return time_predict(fn, X, n_single=20, n_batches=nb)["us_per_flow_b1024_median"]


class Trunc:
    """An XGBoost model used with its first n boosting rounds only."""

    def __init__(self, m, n):
        self.m, self.n = m, n
        self.b = m.m.get_booster()

    def predict(self, X):
        self.b.set_param({"nthread": os.cpu_count() or 1, "device": "cpu"})
        return np.argmax(self.b.inplace_predict(np.asarray(X, np.float32), iteration_range=(0, self.n)), 1)

    def cpu_predict_fn(self):
        b = self.b.copy()
        b.set_param({"nthread": 1, "device": "cpu"})
        n = self.n

        def f(X):
            return np.argmax(b.inplace_predict(X, iteration_range=(0, n)), 1)
        return f


def run(ds, pool_mode):
    tag = f"{ds}_{pool_mode}"
    seed_everything(SEED)
    d = D.load(ds, SEED, CFG.get("caps"), pool_mode=pool_mode)
    classes, benign = d["classes"], d["benign_index"]
    K = len(classes)
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xa, ya, Xte, yte = d["cal_a"]["X"], d["cal_a"]["y"], d["test"]["X"], d["test"]["y"]
    res = {"splits": D.summary(d), "experts": {}, "refs": {}, "cascades": {}}
    log(tag, "loaded", res["splits"])
    # ---------------------------------------------------------------- references on this machine
    for name, ctor in (("DecisionTree", lambda: M.DT()), ("MLP", lambda: M.MLP()), ("EarlyExit-DNN", lambda: M.EarlyExitDNN())):
        try:
            t0 = time.time()
            m = ctor().fit(Xtr, ytr, Xva, yva, K, seed=SEED)
            res["refs"][name] = {"train_seconds": time.time() - t0,
                                 "f1_cal_a": float(f1_score(ya, m.predict(Xa), average="macro")),
                                 "f1_test": float(f1_score(yte, m.predict(Xte), average="macro")),
                                 "us_per_flow": t1(m.cpu_predict_fn(), Xte)}
            log(tag, name, res["refs"][name])
        except Exception:
            res["refs"][name] = {"error": traceback.format_exc()}
            log(tag, name, "FAILED", traceback.format_exc()[-1000:])
        save_json(res, "pilot6", f"{tag}.json")
    # ---------------------------------------------------------------- experts
    fitted = {}
    for name, kw in CFG["experts"].items():
        try:
            log(tag, name, "fit start")
            t0 = time.time()
            m = M.XGB(**kw).fit(Xtr, ytr, Xva, yva, K, seed=SEED)
            tr = time.time() - t0
            best = int(m.m.best_iteration) + 1
            curve = []
            for it in sorted(set([s for s in CFG["stages"] if s < best] + [best])):
                e = Trunc(m, it)
                curve.append({"rounds": it, "f1_cal_a": float(f1_score(ya, e.predict(Xa), average="macro")),
                              "f1_test": float(f1_score(yte, e.predict(Xte), average="macro")),
                              "us_per_flow": t1(e.cpu_predict_fn(), Xte, nb=6)})
            res["experts"][name] = {"train_seconds": tr, "train_device": getattr(m, "train_device", None),
                                    "best_rounds": best, "curve": curve}
            fitted[name] = m
            log(tag, name, f"train={tr:.0f}s", curve[-1])
        except Exception:
            res["experts"][name] = {"error": traceback.format_exc()}
            log(tag, name, "FAILED", traceback.format_exc()[-1500:])
        save_json(res, "pilot6", f"{tag}.json")
    # ---------------------------------------------------------------- choose experts on cal-A
    cands = []
    for name, r in res["experts"].items():
        for c in r.get("curve", []):
            cands.append((name, c["rounds"], c["f1_cal_a"], c["us_per_flow"]))
    within = [c for c in cands if c[3] <= CFG.get("budget_us", 15.0)]
    picks = []
    if within:
        picks.append(max(within, key=lambda c: c[2]))
    if cands:
        top = max(cands, key=lambda c: c[2])
        if not picks or top[:2] != picks[0][:2]:
            picks.append(top)
    res["picks"] = [{"expert": p[0], "rounds": p[1], "f1_cal_a": p[2], "us_per_flow": p[3]} for p in picks]
    log(tag, "picks", res["picks"])
    # ---------------------------------------------------------------- cascades
    for name, rounds, _, _ in picks:
        e = Trunc(fitted[name], rounds)
        try:
            yhat = {s: e.predict(d[s]["X"]) for s in ("cal_a", "cal_b", "test")}
            ytr_e = e.predict(Xtr)
            cpu_fn = e.cpu_predict_fn()
            for depth in CFG["depths"]:
                for ml in CFG["min_leaf"]:
                    key = f"{name}@{rounds}_d{depth}_ml{ml}"
                    t0 = time.time()
                    tree = train_screener(Xtr, ytr_e, depth, min_leaf=ml, seed=SEED)
                    ev = evaluate_cascade(tree, e.predict, d, yhat, classes, benign, CFG["budgets"], order_mode="multi")
                    router = ev.pop("router")
                    ev["exit_rate_cal_b"] = float(router.exit_mask_[tree.apply(d["cal_b"]["X"])].mean())
                    ev["us_per_flow"] = t1(cascade_cpu_fn(router, cpu_fn), Xte)
                    ev["screener_us"] = t1(tree.predict, Xte)
                    ev["seconds"] = time.time() - t0
                    for k in ("report", "report_natural"):
                        ev[k] = {kk: ev[k][kk] for kk in ("macro_f1", "accuracy", "mcc", "benign_fpr")}
                    res["cascades"][key] = ev
                    log(tag, key, f"exit_calB={ev['exit_rate_cal_b']:.3f} exit_test={ev['exit_rate']:.3f} "
                                  f"F1={ev['report']['macro_f1']:.4f} us={ev['us_per_flow']:.2f} leaves={ev['tree_leaves']}")
                    save_json(res, "pilot6", f"{tag}.json")
        except Exception:
            res["cascades"][name] = {"error": traceback.format_exc()}
            log(tag, name, "cascade FAILED", traceback.format_exc()[-1500:])
            save_json(res, "pilot6", f"{tag}.json")


if __name__ == "__main__":
    save_json({**environment(), "packages": PKG_VERSIONS}, "pilot6", "environment.json")
    for r in CFG["runs"]:
        try:
            run(r["dataset"], r.get("pool_mode", "native"))
        except Exception:
            log(r, "FAILED", traceback.format_exc())
    log("done")
