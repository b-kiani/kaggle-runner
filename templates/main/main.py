"""Final experiment for one (dataset, seed): baselines, the certified cascade, ablations, guarantee
validation, budget sweeps and (where configured) drift / label-free recalibration.

All outputs go to /kaggle/working/<dataset>/seed<k>/: JSON summaries + compressed predictions (.npz)
for statistical testing across seeds.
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
from cascade_eval import cascade_cpu_fn, train_screener  # noqa: E402
from certified import CertifiedRouter  # noqa: E402
from common import environment, log, out_dir, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
from metrics import confusion, detection_report  # noqa: E402
import models as M  # noqa: E402
from validation import (certify_plugin, positions, realised, resplit_validation,  # noqa: E402
                        resplit_validation_multi)

CFG = json.load(open(os.path.join(HERE, "main_config.json")))
DS, SEED = CFG["dataset"], int(CFG["seed"])
TAG = os.path.join(DS, f"seed{SEED}")


def timed_cpu(fn, X, heavy=False):
    if heavy:
        return {**time_predict(fn, X, n_single=3, n_batches=2, batch=256), "device": "gpu"}
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(1):
            set_runtime_threads(1)
            return time_predict(fn, X, n_single=CFG.get("n_single", 300), n_batches=CFG.get("n_batches", 20))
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
    ctor = {"XGBoost": M.XGB, "LightGBM": M.LGBM, "RandomForest": M.RF, "DecisionTree": M.DT, "MLP": M.MLP,
            "TabM": M.TabM, "RealMLP": M.RealMLP, "TabPFN-v2": M.TabPFNv2, "EarlyExit-DNN": M.EarlyExitDNN}
    if name == "TwoStage-DT-Ens":
        return M.TwoStage(family_classes=fam, **kw)
    return ctor[name](**kw)


def main():
    seed_everything(SEED)
    d = D.load(DS, SEED, CFG.get("caps"))
    classes, benign = d["classes"], d["benign_index"]
    K = len(classes)
    save_json({**environment(), "packages": PKG_VERSIONS, "config": CFG, "splits": D.summary(d)}, TAG, "run_info.json")
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xte, yte, cte = d["test"]["X"], d["test"]["y"], d["test"]["count"]
    sub = M._stratified_cap(yte, CFG.get("test_sub_per_class", 300) * K, SEED)
    np.savez_compressed(os.path.join(out_dir(TAG), "labels.npz"), y_test=yte.astype(np.int16),
                        count_test=cte.astype(np.int32), sub=sub.astype(np.int32))
    preds = {}
    results, fitted = {}, {}

    # ------------------------------------------------------------------ baselines
    for name in CFG.get("models", []):
        try:
            log("fit", name)
            m = make_model(name, d)
            t0 = time.time()
            m.fit(Xtr, ytr, Xva, yva, K, seed=SEED)
            train_s = time.time() - t0
            heavy = name == "TabPFN-v2"
            t0 = time.time()
            p_sub = m.predict(Xte[sub])
            sub_s = time.time() - t0
            res = {"train_seconds": train_s, "predict_seconds_sub": sub_s, "size_bytes": m.size_bytes(),
                   "complexity": m.complexity(), "info": getattr(m, "info", None),
                   "report_sub": detection_report(yte[sub], p_sub, classes, benign_index=benign)}
            preds[f"{name}__sub"] = p_sub.astype(np.int16)
            if not heavy:
                p = m.predict(Xte)
                preds[name] = p.astype(np.int16)
                res["report"] = detection_report(yte, p, classes, benign_index=benign)
                res["report_natural"] = detection_report(yte, p, classes, benign_index=benign, sample_weight=cte)
                res["confusion"] = confusion(yte, p, K)
                fitted[name] = m
            res["timing"] = timed_cpu(m.cpu_predict_fn() if not heavy else m.predict, Xte[sub] if heavy else Xte, heavy)
            for extra in ("exit_rate", "stage1_exit_rate"):
                if hasattr(m, extra):
                    res[extra] = getattr(m, extra)(Xte)
            results[name] = res
            log(name, f"F1={res.get('report', res['report_sub'])['macro_f1']:.4f} "
                      f"us/flow={res['timing']['us_per_flow_b1024_median']:.2f}")
        except Exception:
            results[name] = {"error": traceback.format_exc()}
            log(name, "FAILED", traceback.format_exc()[-2000:])
        save_json(results, TAG, "baselines.json")
        np.savez_compressed(os.path.join(out_dir(TAG), "preds.npz"), **preds)

    # ------------------------------------------------------------------ ours
    ours_cfg = CFG.get("ours")
    if not ours_cfg:
        log("done (no cascade configured)")
        return
    ours = {}
    B = ours_cfg["budgets"]
    for ename in ours_cfg["experts"]:
        try:
            parts = ename.split("+")
            for pname in parts:
                if pname not in fitted:
                    log("fit expert component", pname)
                    m = make_model(pname, d)
                    m.fit(Xtr, ytr, Xva, yva, K, seed=SEED)
                    fitted[pname] = m
            comps = [fitted[p] for p in parts]
            if len(comps) == 1:
                e_pred, e_cpu = comps[0].predict, comps[0].cpu_predict_fn()
            else:
                e_pred = lambda X, comps=comps: np.argmax(np.mean([c.predict_proba(X) for c in comps], 0), 1)
                cpu_fns = [c for c in comps]

                def e_cpu(X, comps=comps):
                    return np.argmax(np.mean([c.predict_proba(X) for c in comps], 0), 1)
            yhat = {s: e_pred(d[s]["X"]) for s in ("cal_a", "cal_b", "test") + (("cal_b_src",) if "cal_b_src" in d else ())}
            t0 = time.time()
            ytr_e = e_pred(Xtr)
            depth = ours_cfg["depth"]
            tree = train_screener(Xtr, ytr_e, depth, min_leaf=ours_cfg.get("min_leaf", 20), seed=SEED)
            screener_train_s = time.time() - t0
            entry = {"expert_report": detection_report(yte, yhat["test"], classes, benign_index=benign),
                     "expert_timing": timed_cpu(e_cpu, Xte), "depth": depth, "screener_train_seconds": screener_train_s,
                     "screener_leaves": int(tree.get_n_leaves()), "screener_nodes": int(tree.tree_.node_count),
                     "screener_only_report": detection_report(yte, tree.predict(Xte), classes, benign_index=benign)}
            variants = {}

            def run_variant(key, secure=False, order=ours_cfg.get("order", "multi"), use_labels=True, pvalue="binom", budgets=B,
                            tree_=tree, cal_b_key="cal_b"):
                r = CertifiedRouter(tree_, benign_index=benign, delta=budgets["delta"], eps_miss=budgets["eps_miss"],
                                    eps_cons=budgets["eps_cons"], eps_recall=budgets["eps_recall"] if use_labels else None,
                                    secure=secure, pvalue=pvalue)
                ya = d["cal_a"]["y"] if use_labels else None
                yb = d[cal_b_key]["y"] if use_labels else None
                if order == "multi":
                    res = r.fit_multistart(d["cal_a"]["X"], yhat["cal_a"], ya, d[cal_b_key]["X"], yhat[cal_b_key], yb)
                else:
                    r.order_leaves(d["cal_a"]["X"], yhat["cal_a"], ya, mode=order)
                    res = r.certify(d[cal_b_key]["X"], yhat[cal_b_key], yb)
                ex, lp = r.route(Xte)
                final = np.where(ex, lp, yhat["test"])
                v = {"j_hat": int(res.j_hat), "candidate_leaves": int(len(res.order)),
                     "exit_rate": float(ex.mean()), "exit_rate_natural": float((ex * cte).sum() / cte.sum()),
                     "per_class_exit": {classes[k]: float(ex[yte == k].mean()) for k in np.unique(yte)},
                     "budgets": res.budgets,
                     "realised": realised(*_pos_tuple(r, Xte), yhat["test"], yte, benign, res.j_hat, res.budgets),
                     "report": detection_report(yte, final, classes, benign_index=benign),
                     "report_natural": detection_report(yte, final, classes, benign_index=benign, sample_weight=cte),
                     "report_sub": detection_report(yte[sub], final[sub], classes, benign_index=benign)}
                v["timing"] = timed_cpu(cascade_cpu_fn(r, e_cpu), Xte)
                variants[key] = v
                log(ename, key, f"exit={v['exit_rate']:.3f} F1={v['report']['macro_f1']:.4f} "
                                f"us/flow={v['timing']['us_per_flow_b1024_median']:.2f}")
                return r, final, v

            r_main, final_main, _ = run_variant("certified")
            preds[f"Ours[{ename}]"] = final_main.astype(np.int16)
            run_variant("certified_secure", secure=True)
            if ours_cfg.get("ablations", True):
                run_variant("abl_agreement_order", order="agreement")
                run_variant("abl_no_class_conditional", use_labels=False)
                run_variant("abl_hb_pvalues", pvalue="hb")
                tree_lab = train_screener(Xtr, ytr, depth, min_leaf=ours_cfg.get("min_leaf", 20), seed=SEED)
                run_variant("abl_label_trained_screener", tree_=tree_lab)
                for dd in ours_cfg.get("depth_sweep", []):
                    if dd != depth:
                        t_d = train_screener(Xtr, ytr_e, dd, min_leaf=ours_cfg.get("min_leaf", 20), seed=SEED)
                        run_variant(f"abl_depth_{dd}", tree_=t_d)
                # uncertified (plug-in) thresholds on the same calibration data
                pb, lpb = positions(r_main, d["cal_b"]["X"])
                L = len(r_main.order_)
                jp, bud = certify_plugin(pb, lpb, yhat["cal_b"], d["cal_b"]["y"], benign, L, B["eps_miss"],
                                         B["eps_cons"], B["eps_recall"])
                pt, lpt = positions(r_main, Xte)
                variants["abl_plugin_uncertified"] = {"j_hat": jp, **realised(pt, lpt, yhat["test"], yte, benign, jp, bud)}
            # guarantee validation by re-partitioning cal-B ∪ test
            val_cfg = ours_cfg.get("validation", {"R": 200})
            Xpool = np.concatenate([d["cal_b"]["X"], Xte])
            ypool = np.concatenate([d["cal_b"]["y"], yte])
            epool = np.concatenate([yhat["cal_b"], yhat["test"]])
            pp, lpp = positions(r_main, Xpool)
            L = len(r_main.order_)
            # positions under every multi-start order (orders are fixed on cal-A)
            p_list, L_list = [], []
            for mode in ("budget", "clean_first", "attack_first"):
                rr = CertifiedRouter(tree, benign_index=benign, delta=B["delta"], eps_miss=B["eps_miss"],
                                     eps_cons=B["eps_cons"], eps_recall=B["eps_recall"])
                rr.order_leaves(d["cal_a"]["X"], yhat["cal_a"], d["cal_a"]["y"], mode=mode)
                pm, _ = positions(rr, Xpool)
                p_list.append(pm)
                L_list.append(len(rr.order_))
            entry["validation"] = {}
            for n_cal in val_cfg.get("n_cal", [len(d["cal_b"]["y"])]):
                agg, _ = resplit_validation_multi(p_list, lpp, epool, ypool, benign, L_list, n_cal=int(n_cal),
                                                  R=val_cfg.get("R", 200), delta=B["delta"], eps_miss=B["eps_miss"],
                                                  eps_cons=B["eps_cons"], eps_recall=B["eps_recall"], seed=SEED)
                entry["validation"][str(n_cal)] = agg
                log(ename, "validation n_cal", n_cal, agg)
            # plug-in violation frequency on the same re-splits
            rng = np.random.default_rng(SEED)
            viol, exr = [], []
            n_cal = len(d["cal_b"]["y"])
            for _ in range(val_cfg.get("R", 200)):
                perm = rng.permutation(len(pp))
                c_i, e_i = perm[:n_cal], perm[n_cal:]
                jp, bud = certify_plugin(pp[c_i], lpp[c_i], epool[c_i], ypool[c_i], benign, L, B["eps_miss"],
                                         B["eps_cons"], B["eps_recall"])
                rr = realised(pp[e_i], lpp[e_i], epool[e_i], ypool[e_i], benign, jp, bud)
                viol.append(rr["miss"] > B["eps_miss"] or rr["cons"] > B["eps_cons"] or rr["recall_worst_excess"] > 0)
                exr.append(rr["exit_rate"])
            entry["validation_plugin"] = {"viol_any": float(np.mean(viol)), "exit_rate": float(np.mean(exr))}
            # budget sweeps (re-certify only; tree and expert fixed)
            sweeps = {}
            for eps in ours_cfg.get("sweep_eps_cons", []):
                bb = {**B, "eps_cons": eps}
                _, _, v = run_variant(f"sweep_cons_{eps}", budgets=bb)
                sweeps[f"cons_{eps}"] = {k: v[k] for k in ("exit_rate", "realised")}
                sweeps[f"cons_{eps}"]["macro_f1"] = v["report"]["macro_f1"]
            for dl in ours_cfg.get("sweep_delta", []):
                bb = {**B, "delta": dl}
                _, _, v = run_variant(f"sweep_delta_{dl}", budgets=bb)
                sweeps[f"delta_{dl}"] = {"exit_rate": v["exit_rate"], "macro_f1": v["report"]["macro_f1"]}
            entry["sweeps"] = sweeps
            # drift: calibrate on source captures vs target captures (only when a source pool exists)
            if "cal_b_src" in d:
                run_variant("drift_source_calibrated", cal_b_key="cal_b_src")
                run_variant("drift_target_labelfree", use_labels=False)
                entry["drift_recal_n"] = {}
                for n in ours_cfg.get("recal_n", [500, 1000, 2000, 5000, 10000]):
                    idx = np.random.default_rng(SEED).choice(len(d["cal_b"]["y"]), min(n, len(d["cal_b"]["y"])), replace=False)
                    r = CertifiedRouter(tree, benign_index=benign, delta=B["delta"], eps_miss=B["eps_miss"],
                                        eps_cons=B["eps_cons"], eps_recall=None)
                    r.order_leaves(d["cal_a"]["X"], yhat["cal_a"], None)
                    res = r.certify(d["cal_b"]["X"][idx], yhat["cal_b"][idx], None)
                    pt, lpt = positions(r, Xte)
                    entry["drift_recal_n"][str(n)] = realised(pt, lpt, yhat["test"], yte, benign, res.j_hat, res.budgets)
            entry["variants"] = variants
            ours[ename] = entry
        except Exception:
            ours[ename] = {"error": traceback.format_exc()}
            log(ename, "FAILED", traceback.format_exc()[-2000:])
        save_json(ours, TAG, "ours.json")
        np.savez_compressed(os.path.join(out_dir(TAG), "preds.npz"), **preds)
    log("done")


def _pos_tuple(router, X):
    p, lp = positions(router, X)
    return p, lp


if __name__ == "__main__":
    main()
