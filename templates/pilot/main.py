"""Pilot (seed 0): landscape of baselines + screener/expert candidates on one dataset.

Outputs per model: test detection metrics (unique vectors and natural multiplicity), CPU 1-thread
timing, size, complexity, training time. Then, for candidate experts, the certified cascade with
screeners of several depths: exit rates, realised risks vs budgets, cascade metrics and timing.
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from setup_env import ensure  # noqa: E402
PKG_VERSIONS = ensure()

import numpy as np  # noqa: E402

from bench import set_runtime_threads, time_predict  # noqa: E402
from cascade_eval import cascade_cpu_fn, evaluate_cascade, train_screener  # noqa: E402
from common import environment, log, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
from metrics import detection_report  # noqa: E402
import models as M  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "pilot_config.json")))
DS = CFG["dataset"]
SEED = CFG.get("seed", 0)


def timed_cpu(fn, X):
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            set_runtime_threads(1)
            return time_predict(fn, X, n_single=CFG.get("n_single", 200), n_batches=CFG.get("n_batches", 10))
    finally:
        try:
            import torch
            torch.set_num_threads(os.cpu_count())
        except Exception:
            pass


def make_model(name, d):
    fam = [i for i, c in enumerate(d["classes"]) if "ddos" in c.lower()]
    if not fam:  # technique-level labels without a DDoS prefix (CIC IIoT 2025): flood techniques
        fam = [i for i, c in enumerate(d["classes"]) if "flood" in c.lower()]
    kw = CFG.get("model_kwargs", {}).get(name, {})
    return {
        "XGBoost": lambda: M.XGB(**kw),
        "LightGBM": lambda: M.LGBM(**kw),
        "RandomForest": lambda: M.RF(**kw),
        "DecisionTree": lambda: M.DT(**kw),
        "MLP": lambda: M.MLP(**kw),
        "TabM": lambda: M.TabM(**kw),
        "RealMLP": lambda: M.RealMLP(**kw),
        "TabPFN-v2": lambda: M.TabPFNv2(**kw),
        "EarlyExit-DNN": lambda: M.EarlyExitDNN(**kw),
        "TwoStage-DT-Ens": lambda: M.TwoStage(family_classes=fam, **kw),
    }[name]()


def main():
    seed_everything(SEED)
    save_json({**environment(), "packages": PKG_VERSIONS}, DS, "environment.json")
    d = D.load(DS, SEED, CFG.get("caps"))
    classes, benign = d["classes"], d["benign_index"]
    K = len(classes)
    save_json({"splits": D.summary(d), "classes": classes, "features": d["features"]}, DS, "splits.json")
    log("splits", D.summary(d))
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xte, yte, cte = d["test"]["X"], d["test"]["y"], d["test"]["count"]
    # stratified test subsample shared by all methods (TabPFN is too slow for the full test set)
    sub = M._stratified_cap(yte, CFG.get("test_sub_per_class", 300) * len(classes), SEED)
    results, fitted = {}, {}
    for name in CFG["models"]:
        try:
            log("fit", name)
            m = make_model(name, d)
            t0 = time.time()
            m.fit(Xtr, ytr, Xva, yva, K, seed=SEED)
            train_s = time.time() - t0
            heavy = name == "TabPFN-v2"
            t0 = time.time()
            pred_sub = m.predict(Xte[sub])
            pred_s = time.time() - t0
            rep_sub = detection_report(yte[sub], pred_sub, classes, benign_index=benign)
            rep = rep_nat = None
            if not heavy:
                pred = m.predict(Xte)
                rep = detection_report(yte, pred, classes, benign_index=benign)
                rep_nat = detection_report(yte, pred, classes, benign_index=benign, sample_weight=cte)
            tim = timed_cpu(m.cpu_predict_fn(), Xte) if not heavy else \
                time_predict(m.predict, Xte[sub], n_single=3, n_batches=2, batch=256)
            if heavy:
                tim["device"] = "gpu"
            res = {"train_seconds": train_s, "predict_seconds_sub": pred_s, "size_bytes": m.size_bytes(),
                   "complexity": m.complexity(), "timing": tim, "report": rep, "report_natural": rep_nat,
                   "report_sub": rep_sub, "info": getattr(m, "info", None)}
            if name == "EarlyExit-DNN":
                res["exit1_rate_test"] = m.exit_rate(Xte)
            if name == "TwoStage-DT-Ens":
                res["stage1_exit_rate_test"] = m.stage1_exit_rate(Xte)
            results[name] = res
            if not heavy:
                fitted[name] = m
            f1 = rep["macro_f1"] if rep else float("nan")
            log(name, f"macroF1={f1:.4f} sub={rep_sub['macro_f1']:.4f} us/flow={tim['us_per_flow_b1024_median']:.2f} "
                      f"size={res['size_bytes'] / 1e6:.2f}MB train={train_s:.0f}s")
        except Exception:
            results[name] = {"error": traceback.format_exc()}
            log(name, "FAILED", traceback.format_exc()[-1500:])
        save_json(results, DS, "baselines.json")

    # ------------------------------------------------------------- cascade candidates
    budgets = CFG["budgets"]
    casc = {}
    experts = [e for e in CFG["experts"] if e in fitted]
    if CFG.get("blend") and all(e in fitted for e in CFG["blend"]):
        experts.append("+".join(CFG["blend"]))
    for ename in experts:
        try:
            if "+" in ename:
                parts = [fitted[p] for p in ename.split("+")]
                proba = lambda X, parts=parts: np.mean([p.predict_proba(X) for p in parts], axis=0)
                cpu_fns = [p for p in parts]

                def cpu_fn(X, parts=parts):
                    return np.argmax(np.mean([p.predict_proba(X) for p in parts], axis=0), 1)
                e_pred = lambda X: np.argmax(proba(X), 1)
            else:
                e = fitted[ename]
                e_pred = e.predict
                cpu_fn = e.cpu_predict_fn()
            yhat = {s: e_pred(d[s]["X"]) for s in ("cal_a", "cal_b", "test")}
            ytr_e = e_pred(Xtr)
            exp_rep = detection_report(yte, yhat["test"], classes, benign_index=benign)
            exp_rep_sub = detection_report(yte[sub], yhat["test"][sub], classes, benign_index=benign)
            exp_t = timed_cpu(cpu_fn, Xte)
            casc[ename] = {"expert_report": exp_rep, "expert_report_sub": exp_rep_sub, "expert_timing": exp_t,
                           "screeners": {}}
            for depth in CFG["depths"]:
                for target in CFG.get("targets", ["distilled", "labels"]):
                    tgt = ytr_e if target == "distilled" else ytr
                    tree = train_screener(Xtr, tgt, depth, seed=SEED)
                    for mode in CFG.get("order_modes", ["budget"]):
                        key = f"d{depth}_{target}_{mode}"
                        ev = evaluate_cascade(tree, e_pred, d, yhat, classes, benign, budgets, order_mode=mode)
                        ev_sec = evaluate_cascade(tree, e_pred, d, yhat, classes, benign, budgets, order_mode=mode,
                                                  secure=True)
                        ev_sec.pop("router")
                        ev["secure_policy"] = {k: ev_sec[k] for k in ("exit_rate", "exit_rate_natural", "realised",
                                                                         "violations", "j_hat")}
                        ev["secure_policy"]["macro_f1"] = ev_sec["report"]["macro_f1"]
                        router = ev.pop("router")
                        ex_s, lp_s = router.route(Xte[sub])
                        ev["report_sub"] = detection_report(yte[sub], np.where(ex_s, lp_s, yhat["test"][sub]),
                                                            classes, benign_index=benign)
                        ev["timing"] = timed_cpu(cascade_cpu_fn(router, cpu_fn), Xte)
                        ev["screener_only_macro_f1"] = detection_report(yte, tree.predict(Xte), classes)["macro_f1"]
                        casc[ename]["screeners"][key] = ev
                        log(ename, key, f"exit={ev['exit_rate']:.3f} nat={ev['exit_rate_natural']:.3f} "
                                        f"F1={ev['report']['macro_f1']:.4f} (expert {exp_rep['macro_f1']:.4f}) "
                                        f"us/flow={ev['timing']['us_per_flow_b1024_median']:.2f} viol={ev['violations']}")
                        save_json(casc, DS, "cascade.json")
        except Exception:
            casc[ename] = {"error": traceback.format_exc()}
            log(ename, "cascade FAILED", traceback.format_exc()[-1500:])
            save_json(casc, DS, "cascade.json")
    log("done")


if __name__ == "__main__":
    main()
