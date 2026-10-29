"""Stage C (CPU-only kernel): one dataset, every seed.

  1. Re-derive the seed's splits (pure function of vector hash and seed, identical to stage G).
  2. Fit the CPU baselines (decision tree, LightGBM, random forest, two-stage DT->ensemble).
  3. Load the stage-G models (moved to CPU) and build an architecture twin for RealMLP.
  4. Time EVERY method on this one machine, one thread, interleaved rounds (bench_all).
  5. Ours: distil the screener from the expert, certify the exit policy (Learn-then-Test, multi-start
     fixed-sequence testing), evaluate; ablations; guarantee validation by re-splitting; budget sweeps;
     calibration-size study; drift with label-free recalibration where a source pool exists;
     exit rules for interpretability.
Outputs: /kaggle/working/<dataset>/seed<k>/{c_run_info.json, c_results.json, ours.json, c_preds.npz}
"""
import glob
import json
import os
import pickle
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from setup_env import ensure  # noqa: E402
PKG_VERSIONS = ensure()

import numpy as np  # noqa: E402

from bench import bench_all  # noqa: E402
from cascade_eval import cascade_cpu_fn, export_rules, train_screener  # noqa: E402
from evasion import evasion_curve  # noqa: E402
from certified import CertifiedRouter  # noqa: E402
from common import environment, log, out_dir, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
from metrics import confusion, detection_report  # noqa: E402
import models as M  # noqa: E402
from registry import make_model, test_subsample  # noqa: E402
from validation import certify_plugin, positions, realised, resplit_validation_multi  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "cstage_config.json")))
M.set_weighting(CFG.get("weighting", "none"))
DS = CFG["dataset"]
OURS_NAME = CFG.get("ours_name", "Ours")


def g_model_path(seed, name):
    hits = glob.glob(f"/kaggle/input/**/{DS}/seed{seed}/models/{name}.pkl", recursive=True) + \
        glob.glob(f"g_out/{DS}/seed{seed}/models/{name}.pkl")
    return hits[0] if hits else None


def g_preds(seed):
    hits = glob.glob(f"/kaggle/input/**/{DS}/seed{seed}/g_preds.npz", recursive=True) + \
        glob.glob(f"g_out/{DS}/seed{seed}/g_preds.npz")
    return dict(np.load(hits[0])) if hits else {}


def realmlp_twin(Xtr, ytr, extra):
    """CPU twin of RealMLP: same configuration, trained one epoch on 5k flows; inference cost depends only
    on the architecture, so it is timed in place of the GPU-trained model."""
    from pytabkit import RealMLP_TD_Classifier
    idx = M._stratified_cap(ytr, 5000, 0)
    twin = RealMLP_TD_Classifier(device="cpu", random_state=0, n_cv=1, n_refit=0, n_epochs=1, verbosity=0, **extra)
    twin.fit(Xtr[idx], ytr[idx])
    return twin.predict


def run_seed(seed):
    tag = os.path.join(DS, f"seed{seed}")
    seed_everything(seed)
    d = D.load(DS, seed, CFG.get("caps"), pool_mode=CFG.get("pool_mode", "native"))
    classes, benign, feats = d["classes"], d["benign_index"], d["features"]
    K = len(classes)
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xte, yte, cte = d["test"]["X"], d["test"]["y"], d["test"]["count"]
    sub = test_subsample(yte, CFG.get("test_sub_per_class", 200), seed)
    save_json({**environment(), "packages": PKG_VERSIONS, "config": CFG, "splits": D.summary(d),
               "test_sub_n": int(len(sub))}, tag, "c_run_info.json")
    results, preds, cpu_fns, fitted_cpu = {}, {}, {}, {}

    # ------------------------------------------------------------------ CPU baselines
    for name in CFG.get("cpu_models", []):
        try:
            log(seed, "fit", name)
            m = make_model(name, d, CFG.get("model_kwargs", {}))
            t0 = time.time()
            m.fit(Xtr, ytr, Xva, yva, K, seed=seed)
            train_s = time.time() - t0
            p = m.predict(Xte)
            res = {"train_seconds": train_s, "train_device": "cpu", "size_bytes": m.size_bytes(),
                   "complexity": m.complexity(), "info": getattr(m, "info", None),
                   "report": detection_report(yte, p, classes, benign_index=benign),
                   "report_natural": detection_report(yte, p, classes, benign_index=benign, sample_weight=cte),
                   "report_sub": detection_report(yte[sub], p[sub], classes, benign_index=benign),
                   "confusion": confusion(yte, p, K)}
            for extra in ("exit_rate", "stage1_exit_rate"):
                if hasattr(m, extra):
                    res[extra] = getattr(m, extra)(Xte)
                    res[extra + "_per_class"] = {classes[k]: getattr(m, extra)(Xte[yte == k]) for k in np.unique(yte)}
            results[name] = res
            preds[name] = p.astype(np.int16)
            cpu_fns[name] = m.cpu_predict_fn()
            fitted_cpu[name] = m
            log(seed, name, f"F1={res['report']['macro_f1']:.4f} train={train_s:.0f}s")
        except Exception:
            results[name] = {"error": traceback.format_exc()}
            log(seed, name, "FAILED", traceback.format_exc()[-2000:])
        save_json(results, tag, "c_results.json")

    # ------------------------------------------------------------------ stage-G models
    loaded = {}
    gp = g_preds(seed)
    for name in CFG.get("loaded_models", []):
        try:
            path = g_model_path(seed, name)
            if path is None:
                raise FileNotFoundError(f"no stage-G model for {name}")
            with open(path, "rb") as f:
                m = pickle.load(f)
            loaded[name] = m
            cpu_fns[name] = m.cpu_predict_fn()
            check = {}
            if name in gp:
                # the loaded model must reproduce stage G's test predictions (sanity check on 5k flows)
                ii = np.random.default_rng(seed).choice(len(yte), min(5000, len(yte)), replace=False)
                check = {"agreement_with_stage_g": float(np.mean(cpu_fns[name](Xte[ii]) == gp[name][ii]))}
            results[name] = {"loaded_from": path, **check}
            log(seed, "loaded", name, check)
        except Exception:
            results[name] = {"error": traceback.format_exc()}
            log(seed, "load", name, "FAILED", traceback.format_exc()[-1500:])
    if CFG.get("realmlp_twin") is not None:
        try:
            cpu_fns["RealMLP"] = realmlp_twin(Xtr, ytr, CFG["realmlp_twin"])
            results["RealMLP"] = {"timed_with": "architecture twin (1 epoch, 5k flows), CPU"}
        except Exception:
            results["RealMLP"] = {"error": traceback.format_exc()}
            log(seed, "RealMLP twin FAILED", traceback.format_exc()[-1500:])

    # ------------------------------------------------------------------ ours
    ours_all = {}
    oc = CFG.get("ours")
    main_router = None
    for ei, ename in enumerate(([oc["expert"]] + oc.get("extra_experts", [])) if oc else []):
        try:
            e = loaded.get(ename) or fitted_cpu.get(ename)
            if e is None:
                log(seed, "fit expert", ename)
                e = make_model(ename, d, CFG.get("model_kwargs", {})).fit(Xtr, ytr, Xva, yva, K, seed=seed)
            e_cpu = e.cpu_predict_fn()
            splits = ["cal_a", "cal_b", "test"] + (["cal_b_src"] if "cal_b_src" in d else [])
            yhat = {s: e.predict(d[s]["X"]) for s in splits}
            ytr_e = e.predict(Xtr)
            oc_run = dict(oc)
            if oc.get("evasion"):
                oc_run["evasion"] = {**oc["evasion"], "_expert": e.predict}
            entry, variants = run_ours(seed, d, sub, ename, e_cpu, yhat, ytr_e, oc_run, full=(ei == 0))
            ours_all[ename] = entry
            if ei == 0:
                main_router = variants.pop("_router")
                preds[OURS_NAME] = entry["variants"]["certified"].pop("_final").astype(np.int16)
                preds[OURS_NAME + "-secure"] = entry["variants"]["certified_secure"].pop("_final").astype(np.int16)
                cpu_fns[OURS_NAME] = cascade_cpu_fn(main_router, e_cpu)
                cpu_fns[OURS_NAME + "-secure"] = cascade_cpu_fn(variants.pop("_router_secure"), e_cpu)
                cpu_fns[OURS_NAME + "-screener"] = entry.pop("_screener_fn")
            else:
                cpu_fns[f"{OURS_NAME}[{ename}]"] = cascade_cpu_fn(variants.pop("_router"), e_cpu)
                variants.pop("_router_secure", None)
                entry.pop("_screener_fn", None)
                for v in entry["variants"].values():
                    v.pop("_final", None)
        except Exception:
            ours_all[ename] = {"error": traceback.format_exc()}
            log(seed, "ours", ename, "FAILED", traceback.format_exc()[-2500:])
        save_json(ours_all, tag, "ours.json")
    np.savez_compressed(os.path.join(out_dir(tag), "c_preds.npz"), sub=sub.astype(np.int32),
                        y_test=yte.astype(np.int16), count_test=cte.astype(np.int32), **preds)

    # ------------------------------------------------------------------ one benchmark for every method
    log(seed, "benchmark", sorted(cpu_fns))
    bcfg = CFG.get("bench", {})
    timing = bench_all(cpu_fns, Xte, rounds=bcfg.get("rounds", 3), n_single=bcfg.get("n_single", 300),
                       n_batches=bcfg.get("n_batches", 21), seed=seed, log=log)
    for k, v in timing.items():
        results.setdefault(k, {})["timing"] = v
        log(seed, k, f"{v['us_per_flow_b1024_median']:.2f} us/flow  b1 {v['latency_us_b1_median']:.1f} us")
    save_json(results, tag, "c_results.json")
    # the same benchmark on the natural traffic mix: test vectors drawn in proportion to how often they
    # occur in the capture (duplicates are real repeated windows); matters for input-dependent cost
    rng = np.random.default_rng(seed)
    n_nat = bcfg.get("n_batches", 21) * 1024 + bcfg.get("n_single", 300) + 100
    X_nat = Xte[rng.choice(len(Xte), size=n_nat, replace=True, p=cte / cte.sum())]
    timing_nat = bench_all(cpu_fns, X_nat, rounds=bcfg.get("rounds", 3), n_single=bcfg.get("n_single", 300),
                           n_batches=bcfg.get("n_batches", 21), seed=seed + 7, log=log)
    for k, v in timing_nat.items():
        results.setdefault(k, {})["timing_natural"] = v
        log(seed, k, f"natural mix {v['us_per_flow_b1024_median']:.2f} us/flow")
    save_json(results, tag, "c_results.json")
    log(seed, "done")


def run_ours(seed, d, sub, ename, e_cpu, yhat, ytr_e, oc, full=True):
    classes, benign, feats = d["classes"], d["benign_index"], d["features"]
    Xtr, ytr = d["train"]["X"], d["train"]["y"]
    Xte, yte, cte = d["test"]["X"], d["test"]["y"], d["test"]["count"]
    B = oc["budgets"]
    depth, min_leaf = oc["depth"], oc.get("min_leaf", 20)
    t0 = time.time()
    tree = train_screener(Xtr, ytr_e, depth, min_leaf=min_leaf, seed=seed)
    screener_s = time.time() - t0
    entry = {"expert": ename, "depth": depth, "min_leaf": min_leaf, "budgets": B,
             "expert_report": detection_report(yte, yhat["test"], classes, benign_index=benign),
             "expert_report_sub": detection_report(yte[sub], yhat["test"][sub], classes, benign_index=benign),
             "screener_train_seconds": screener_s, "screener_leaves": int(tree.get_n_leaves()),
             "screener_size_bytes": int(M._pickle_size(tree)),
             "screener_nodes": int(tree.tree_.node_count), "screener_depth": int(tree.get_depth()),
             "screener_only_report": detection_report(yte, tree.predict(Xte), classes, benign_index=benign),
             "_screener_fn": tree.predict}
    variants = {}

    def run_variant(key, secure=False, order=oc.get("order", "multi"), use_labels=True, pvalue="binom", budgets=B,
                    tree_=tree, cal_b_key="cal_b", keep_final=False, rules=False):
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
        pt, lpt = positions(r, Xte)
        v = {"j_hat": int(res.j_hat), "candidate_leaves": int(len(res.order)),
             "chosen_order": getattr(r, "chosen_mode_", order), "multistart": getattr(r, "multistart_info_", None),
             "exit_rate": float(ex.mean()), "exit_rate_natural": float((ex * cte).sum() / cte.sum()),
             "exit_rate_cal_b": float(r.exit_mask_[tree_.apply(d[cal_b_key]["X"])].mean()),
             "per_class_exit": {classes[k]: float(ex[yte == k].mean()) for k in np.unique(yte)},
             "budgets": res.budgets,
             "realised": realised(pt, lpt, yhat["test"], yte, benign, res.j_hat, res.budgets),
             "report": detection_report(yte, final, classes, benign_index=benign),
             "report_natural": detection_report(yte, final, classes, benign_index=benign, sample_weight=cte),
             "report_sub": detection_report(yte[sub], final[sub], classes, benign_index=benign),
             "path_tail": res.path[-5:]}
        if keep_final:
            v["_final"] = final
        if rules:
            v["rules"] = export_rules(tree_, r, feats, classes, Xte, top=oc.get("rules_top", 25))
        variants[key] = v
        log(seed, ename, key, f"exit={v['exit_rate']:.3f} F1={v['report']['macro_f1']:.4f} "
                              f"(expert {entry['expert_report']['macro_f1']:.4f}) realised={ {k: round(x, 5) for k, x in v['realised'].items()} }")
        return r, final, v

    r_main, _, _ = run_variant("certified", keep_final=True, rules=full)
    r_sec, _, _ = run_variant("certified_secure", secure=True, keep_final=True)
    variants["_router"], variants["_router_secure"] = r_main, r_sec
    entry["variants"] = variants
    if not full:
        return entry, variants
    # ---------------------------------------------------------------- screener-guided evasion (feature space)
    ev_cfg = oc.get("evasion")
    if ev_cfg:
        try:
            att = np.flatnonzero((yte != benign) & (yhat["test"] != benign))
            att = att[M._stratified_cap(yte[att], ev_cfg.get("n", 2000), seed)]
            scale = d["train"]["X"].std(0)
            entry["evasion"] = evasion_curve(tree, r_main.exit_mask_, r_main.leaf_class_, benign, ev_cfg["_expert"],
                                             Xte[att], scale, ev_cfg.get("taus", [0, 0.05, 0.1, 0.25, 0.5, 1, 2, 5]),
                                             k_nearest=ev_cfg.get("k_nearest", 10))
            log(seed, ename, "evasion", {k: entry["evasion"][k] for k in ("efficient", "secure")})
        except Exception:
            entry["evasion"] = {"error": traceback.format_exc()}
            log(seed, ename, "evasion FAILED", traceback.format_exc()[-1500:])
    B_ = B
    if oc.get("ablations", True):
        run_variant("abl_agreement_order", order="agreement")
        run_variant("abl_budget_order_only", order="budget")
        run_variant("abl_no_class_conditional", use_labels=False)
        run_variant("abl_hb_pvalues", pvalue="hb")
        tree_lab = train_screener(Xtr, ytr, depth, min_leaf=min_leaf, seed=seed)
        run_variant("abl_label_trained_screener", tree_=tree_lab)
        for dd in oc.get("depth_sweep", []):
            if dd != depth:
                t_d = train_screener(Xtr, ytr_e, dd, min_leaf=min_leaf, seed=seed)
                run_variant(f"abl_depth_{dd}", tree_=t_d)
        # uncertified plug-in rule on the same calibration data (largest prefix with empirical risks within budget)
        pb, lpb = positions(r_main, d["cal_b"]["X"])
        L = len(r_main.order_)
        jp, bud = certify_plugin(pb, lpb, yhat["cal_b"], d["cal_b"]["y"], benign, L, B_["eps_miss"], B_["eps_cons"],
                                 B_["eps_recall"])
        pt, lpt = positions(r_main, Xte)
        variants["abl_plugin_uncertified"] = {"j_hat": int(jp), "realised": realised(pt, lpt, yhat["test"], yte, benign,
                                                                                   jp, bud)}
    # ---------------------------------------------------------------- guarantee validation by re-splitting
    val = oc.get("validation", {"R": 200})
    Xpool = np.concatenate([d["cal_b"]["X"], Xte])
    ypool = np.concatenate([d["cal_b"]["y"], yte])
    epool = np.concatenate([yhat["cal_b"], yhat["test"]])
    p_list, L_list, lpp = [], [], None
    for mode in ("budget", "clean_first", "attack_first"):
        rr = CertifiedRouter(tree, benign_index=benign, delta=B_["delta"], eps_miss=B_["eps_miss"],
                             eps_cons=B_["eps_cons"], eps_recall=B_["eps_recall"])
        rr.order_leaves(d["cal_a"]["X"], yhat["cal_a"], d["cal_a"]["y"], mode=mode)
        pm, lpp = positions(rr, Xpool)
        p_list.append(pm)
        L_list.append(len(rr.order_))
    entry["validation"] = {}
    n_cal_default = len(d["cal_b"]["y"])
    for n_cal in val.get("n_cal", ["default"]):
        n_cal = n_cal_default if n_cal == "default" else int(min(n_cal, n_cal_default))
        agg, rows = resplit_validation_multi(p_list, lpp, epool, ypool, benign, L_list, n_cal=n_cal, R=val.get("R", 200),
                                             delta=B_["delta"], eps_miss=B_["eps_miss"], eps_cons=B_["eps_cons"],
                                             eps_recall=B_["eps_recall"], seed=seed)
        agg["exit_rates"] = [float(r_["exit_rate"]) for r_ in rows]
        agg["cons_values"] = [float(r_["cons"]) for r_ in rows]
        agg["recall_excess_values"] = [float(r_["recall_worst_excess"]) for r_ in rows]
        entry["validation"][str(n_cal)] = agg
        log(seed, ename, "validation n_cal", n_cal, {k: agg[k] for k in ("exit_rate", "viol_any", "viol_cons", "viol_recall")})
    # plug-in rule on the same re-splits (fixed budget-order, as a practitioner would tune it)
    rng = np.random.default_rng(seed)
    viol, exr, cons_v = [], [], []
    pp, L = p_list[0], L_list[0]
    for _ in range(val.get("R", 200)):
        perm = rng.permutation(len(pp))
        c_i, e_i = perm[:n_cal_default], perm[n_cal_default:]
        jp, bud = certify_plugin(pp[c_i], lpp[c_i], epool[c_i], ypool[c_i], benign, L, B_["eps_miss"], B_["eps_cons"],
                                 B_["eps_recall"])
        rr_ = realised(pp[e_i], lpp[e_i], epool[e_i], ypool[e_i], benign, jp, bud)
        viol.append(rr_["miss"] > B_["eps_miss"] or rr_["cons"] > B_["eps_cons"] or rr_["recall_worst_excess"] > 0)
        exr.append(rr_["exit_rate"])
        cons_v.append(rr_["cons"])
    entry["validation_plugin"] = {"viol_any": float(np.mean(viol)), "exit_rate": float(np.mean(exr)),
                                  "exit_rates": [float(x) for x in exr], "cons_values": [float(x) for x in cons_v]}
    log(seed, ename, "plug-in violation frequency", entry["validation_plugin"]["viol_any"])
    # ---------------------------------------------------------------- budget sweeps (tree and expert fixed)
    sweeps = {}
    for eps in oc.get("sweep_eps_cons", []):
        _, _, v = run_variant(f"sweep_cons_{eps}", budgets={**B_, "eps_cons": eps, "eps_recall": max(B_["eps_recall"], eps)})
        sweeps[f"cons_{eps}"] = {"exit_rate": v["exit_rate"], "macro_f1": v["report"]["macro_f1"],
                                 "realised": v["realised"]}
    for dl in oc.get("sweep_delta", []):
        _, _, v = run_variant(f"sweep_delta_{dl}", budgets={**B_, "delta": dl})
        sweeps[f"delta_{dl}"] = {"exit_rate": v["exit_rate"], "macro_f1": v["report"]["macro_f1"]}
    entry["sweeps"] = sweeps
    # ---------------------------------------------------------------- calibration size (cal-B subsamples)
    entry["calibration_size"] = {}
    for n in oc.get("cal_sizes", []):
        rr = CertifiedRouter(tree, benign_index=benign, delta=B_["delta"], eps_miss=B_["eps_miss"],
                             eps_cons=B_["eps_cons"], eps_recall=B_["eps_recall"])
        idx = M._stratified_cap(d["cal_b"]["y"], n, seed)
        res = rr.fit_multistart(d["cal_a"]["X"], yhat["cal_a"], d["cal_a"]["y"], d["cal_b"]["X"][idx],
                                yhat["cal_b"][idx], d["cal_b"]["y"][idx])
        pt, lpt = positions(rr, Xte)
        entry["calibration_size"][str(n)] = {"n": int(len(idx)), **realised(pt, lpt, yhat["test"], yte, benign,
                                                                            res.j_hat, res.budgets)}
    # ---------------------------------------------------------------- drift: source vs target calibration
    if "cal_b_src" in d:
        run_variant("drift_source_calibrated", cal_b_key="cal_b_src")
        run_variant("drift_target_labelfree", use_labels=False)
        run_variant("drift_source_labelfree", use_labels=False, cal_b_key="cal_b_src")
        entry["drift_recal_n"] = {}
        for n in oc.get("recal_n", [500, 1000, 2000, 5000, 10000]):
            idx = np.random.default_rng(seed).choice(len(d["cal_b"]["y"]), min(n, len(d["cal_b"]["y"])), replace=False)
            rr = CertifiedRouter(tree, benign_index=benign, delta=B_["delta"], eps_miss=B_["eps_miss"],
                                 eps_cons=B_["eps_cons"], eps_recall=None)
            res = rr.fit_multistart(d["cal_a"]["X"], yhat["cal_a"], None, d["cal_b"]["X"][idx], yhat["cal_b"][idx], None)
            pt, lpt = positions(rr, Xte)
            entry["drift_recal_n"][str(n)] = realised(pt, lpt, yhat["test"], yte, benign, res.j_hat, res.budgets)
    return entry, variants


if __name__ == "__main__":
    for s in CFG["seeds"]:
        try:
            run_seed(int(s))
        except Exception:
            log("seed", s, "FAILED", traceback.format_exc())
    log("done")
