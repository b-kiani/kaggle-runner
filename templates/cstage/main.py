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
from certified import DEFAULT_STARTS, LEGACY_STARTS, CertifiedRouter  # noqa: E402
from common import environment, log, out_dir, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
from metrics import confusion, detection_report  # noqa: E402
import models as M  # noqa: E402
import ours as O  # noqa: E402
from registry import make_model, test_subsample  # noqa: E402
from validation import (plugin_router, realised_router, resplit_validation_plugin,  # noqa: E402
                        resplit_validation_router)

CFG = json.load(open(os.path.join(HERE, "cstage_config.json")))
M.set_weighting(CFG.get("weighting", "none"))
DS = CFG["dataset"]
OURS_NAME = CFG.get("ours_name", "Ours")


def g_model_path(seed, name):
    hits = glob.glob(f"/kaggle/input/**/{DS}/seed{seed}/models/{name}.pkl", recursive=True) + \
        glob.glob(f"g_out/{DS}/seed{seed}/models/{name}.pkl")
    return hits[0] if hits else None


def g_preds(seed):
    """Test predictions saved by every attached GPU stage (baselines and the reference expert), merged."""
    hits = glob.glob(f"/kaggle/input/**/{DS}/seed{seed}/g_preds.npz", recursive=True) + \
        glob.glob(f"g_out/{DS}/seed{seed}/g_preds.npz")
    out = {}
    for h in hits:
        out.update(dict(np.load(h)))
    return out


def ours_artifacts(seed):
    """Stage-G artefacts of the proposed detector for one seed (reference predictions, screener, certified
    routers and specialists), or None."""
    hits = glob.glob(f"/kaggle/input/**/{DS}/seed{seed}/ours/screener.pkl", recursive=True) + \
        glob.glob(f"g_out/{DS}/seed{seed}/ours/screener.pkl")
    if not hits:
        return None
    base = os.path.dirname(hits[0])
    rp = np.load(os.path.join(base, "ref_preds.npz"))
    art = {"ref_preds": {k: rp[k].astype(np.int64) for k in rp.files}, "tree": O.load(hits[0]), "routers": {},
           "specs": {}, "dir": base}
    for key in ("certified", "certified_secure"):
        art["routers"][key] = O.load(os.path.join(base, f"router_{key}.pkl"))
        art["specs"][key] = O.load(os.path.join(base, f"spec_{key}.pkl"))
    return art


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
    if oc:
        ename = oc["expert"]
        try:
            e = loaded.get(ename) or fitted_cpu.get(ename)          # reference expert (not deployed)
            art = ours_artifacts(seed)
            if art is None:
                raise FileNotFoundError("no stage-G artefacts of the proposed detector (screener, routers, specialists)")
            yhat = art["ref_preds"]
            oc_run = dict(oc)
            if oc.get("evasion"):
                oc_run["evasion"] = {**oc["evasion"], "_expert": e.predict}
            entry, variants = run_ours(seed, d, sub, ename, yhat, oc_run, art)
            ours_all[ename] = entry
            tree, routers, specs = art["tree"], art["routers"], art["specs"]
            preds[OURS_NAME] = entry["variants"]["certified"].pop("_final").astype(np.int16)
            preds[OURS_NAME + "-secure"] = entry["variants"]["certified_secure"].pop("_final").astype(np.int16)
            for v in entry["variants"].values():
                v.pop("_final", None)
            cpu_fns[OURS_NAME] = O.cascade_cpu_fn(routers["certified"], tree, specs["certified"].cpu_predict_fn())
            cpu_fns[OURS_NAME + "-secure"] = O.cascade_cpu_fn(routers["certified_secure"], tree,
                                                              specs["certified_secure"].cpu_predict_fn())
            cpu_fns[OURS_NAME + "-refslow"] = O.cascade_cpu_fn(routers["certified"], tree, e.cpu_predict_fn())
            cpu_fns[OURS_NAME + "-screener"] = tree.predict
            for key in ("certified", "certified_secure"):
                results[OURS_NAME + ("" if key == "certified" else "-secure")] = {
                    "size_bytes": int(M._pickle_size(tree)) + int(specs[key].size_bytes()),
                    "specialist": specs[key].complexity()}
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


def run_ours(seed, d, sub, ename, yhat, oc, art):
    """Analyses of the proposed detector. The screener, the two deployed exit policies (main and secure) and
    their specialists come from stage G (art); every other variant is re-certified here against the
    reference expert's predictions (yhat) and uses the reference expert as its slow path."""
    classes, benign, feats = d["classes"], d["benign_index"], d["features"]
    Xtr, ytr = d["train"]["X"], d["train"]["y"]
    Xte, yte, cte = d["test"]["X"], d["test"]["y"], d["test"]["count"]
    ytr_e = yhat["train"]
    B = oc["budgets"]
    depth, min_leaf = oc["depth"], oc.get("min_leaf", 20)
    starts = tuple(tuple(x) for x in oc.get("starts", DEFAULT_STARTS))
    tree = art["tree"]
    entry = {"expert": ename, "depth": depth, "min_leaf": min_leaf, "budgets": B, "starts": [list(x) for x in starts],
             "expert_report": detection_report(yte, yhat["test"], classes, benign_index=benign),
             "expert_report_sub": detection_report(yte[sub], yhat["test"][sub], classes, benign_index=benign),
             "screener_leaves": int(tree.get_n_leaves()),
             "screener_size_bytes": int(M._pickle_size(tree)),
             "screener_nodes": int(tree.tree_.node_count), "screener_depth": int(tree.get_depth()),
             "screener_only_report": detection_report(yte, tree.predict(Xte), classes, benign_index=benign)}
    split_names = [s_ for s_ in ("cal_a", "cal_b", "cal_b_src", "test") if s_ in d]
    leaves_cache = {id(tree): {s_: tree.apply(d[s_]["X"]) for s_ in split_names}}

    def leaves_of(tree_, split):
        c = leaves_cache.setdefault(id(tree_), {})
        if split not in c:
            c[split] = tree_.apply(d[split]["X"])
        return c[split]

    def make_router(budgets=B, secure=False, use_labels=True, pvalue="binom", tree_=tree):
        return CertifiedRouter(tree_, benign_index=benign, delta=budgets["delta"], eps_miss=budgets["eps_miss"],
                               eps_cons=budgets["eps_cons"], eps_recall=budgets["eps_recall"] if use_labels else None,
                               secure=secure, pvalue=pvalue)

    variants = {}

    def run_variant(key, secure=False, starts_=starts, use_labels=True, pvalue="binom", budgets=B, tree_=tree,
                    cal_b_key="cal_b", keep_final=False, rules=False, cal_idx=None, deployed=None):
        r = make_router(budgets, secure, use_labels, pvalue, tree_)
        ya = d["cal_a"]["y"] if use_labels else None
        lb, eb, yb = leaves_of(tree_, cal_b_key), yhat[cal_b_key], d[cal_b_key]["y"] if use_labels else None
        if cal_idx is not None:
            lb, eb, yb = lb[cal_idx], eb[cal_idx], (None if yb is None else yb[cal_idx])
        res = r.fit_multistart_leaves(leaves_of(tree_, "cal_a"), yhat["cal_a"], ya, lb, eb, yb, starts=starts_,
                                      split_seed=seed)
        lt = leaves_of(tree_, "test")
        slow = yhat["test"]
        extra = {}
        if deployed is not None:
            # deployed policy: stage G's router (identical procedure and inputs) and its specialist slow path
            rg, spec = art["routers"][deployed], art["specs"][deployed]
            extra["matches_stage_g"] = bool(np.array_equal(rg.exit_mask_, r.exit_mask_))
            r = rg
            dte = ~r.exit_mask_[lt]
            slow = yhat["test"].copy()
            if dte.any():
                slow[dte] = spec.predict(Xte[dte])
            final_ref = np.where(r.exit_mask_[lt], r.leaf_class_[lt], yhat["test"])
            extra["report_reference_slow_path"] = detection_report(yte, final_ref, classes, benign_index=benign)
            extra["specialist"] = spec.complexity()
            extra["deferred_accuracy"] = {"specialist": float(np.mean(slow[dte] == yte[dte])) if dte.any() else None,
                                          "reference": float(np.mean(yhat["test"][dte] == yte[dte])) if dte.any() else None}
        ex, lp = r.exit_mask_[lt], r.leaf_class_[lt]
        final = np.where(ex, lp, slow)
        rr = realised_router(r, lt, yhat["test"], yte, benign) if use_labels else \
            realised_router(r, lt, yhat["test"], yte, benign)
        v = {"j_hat": int(res.j_hat), "candidate_leaves": int(len(res.order)), "chosen_start": r.chosen_mode_,
             "multistart": r.multistart_info_, "stop": res.stop,
             "exit_rate": float(ex.mean()), "exit_rate_natural": float((ex * cte).sum() / cte.sum()),
             "exit_rate_cal_b": float(r.exit_mask_[leaves_of(tree_, cal_b_key)].mean()),
             "per_class_exit": {classes[k]: float(ex[yte == k].mean()) for k in np.unique(yte)},
             "budgets": res.budgets, "realised": rr,
             "per_class_recall_loss": {classes[k]: float(np.mean((yhat["test"][yte == k] == k) & ex[yte == k]
                                                                 & (lp[yte == k] != k))) for k in np.unique(yte)},
             "report": detection_report(yte, final, classes, benign_index=benign),
             "report_natural": detection_report(yte, final, classes, benign_index=benign, sample_weight=cte),
             "report_sub": detection_report(yte[sub], final[sub], classes, benign_index=benign),
             "path_tail": res.path[-5:], **extra}
        if keep_final:
            v["_final"] = final
        if rules:
            v["rules"] = export_rules(tree_, r, feats, classes, Xte, top=oc.get("rules_top", 25))
        variants[key] = v
        log(seed, ename, key, f"exit={v['exit_rate']:.3f} F1={v['report']['macro_f1']:.4f} "
                              f"(expert {entry['expert_report']['macro_f1']:.4f}) start={r.chosen_mode_} "
                              f"realised={ {k: round(x, 5) for k, x in rr.items()} }")
        return r, final, v

    r_main, _, _ = run_variant("certified", keep_final=True, rules=True, deployed="certified")
    r_sec, _, _ = run_variant("certified_secure", secure=True, keep_final=True, deployed="certified_secure")
    run_variant("certified_refslow")          # same policy, reference expert as the slow path (no specialist)
    entry["variants"] = variants
    # ---------------------------------------------------------------- screener-guided evasion (feature space)
    ev_cfg = oc.get("evasion")
    if ev_cfg:
        try:
            att = np.flatnonzero((yte != benign) & (yhat["test"] != benign))
            att = att[M._stratified_cap(yte[att], ev_cfg.get("n", 2000), seed)]
            scale = d["train"]["X"].std(0)
            # slow paths as deployed: each policy's specialist
            entry["evasion"] = evasion_curve(tree, r_main.exit_mask_, r_main.leaf_class_, benign,
                                             art["specs"]["certified_secure"].predict,
                                             Xte[att], scale, ev_cfg.get("taus", [0, 0.05, 0.1, 0.25, 0.5, 1, 2, 5]),
                                             k_nearest=ev_cfg.get("k_nearest", 10),
                                             expert_predict_efficient=art["specs"]["certified"].predict)
            entry["evasion_reference_slow_path"] = evasion_curve(
                tree, r_main.exit_mask_, r_main.leaf_class_, benign, ev_cfg["_expert"], Xte[att], scale,
                ev_cfg.get("taus", [0, 0.05, 0.1, 0.25, 0.5, 1, 2, 5]), k_nearest=ev_cfg.get("k_nearest", 10))
            log(seed, ename, "evasion", {k: entry["evasion"][k] for k in ("efficient", "secure")})
        except Exception:
            entry["evasion"] = {"error": traceback.format_exc()}
            log(seed, ename, "evasion FAILED", traceback.format_exc()[-1500:])
    B_ = B
    if oc.get("ablations", True):
        run_variant("abl_legacy_procedure", starts_=LEGACY_STARTS)
        run_variant("abl_A_starts_only", starts_=tuple(x for x in starts if x[0] == "A"))
        run_variant("abl_B1_starts_only", starts_=tuple(x for x in starts if x[0] == "B1"))
        run_variant("abl_no_feasibility", starts_=tuple((a, m.replace("feasible_", "")) for a, m in starts))
        run_variant("abl_no_class_conditional", use_labels=False)
        run_variant("abl_hb_pvalues", pvalue="hb")
        tree_lab = train_screener(Xtr, ytr, depth, min_leaf=min_leaf, seed=seed)
        run_variant("abl_label_trained_screener", tree_=tree_lab)
        for dd in oc.get("depth_sweep", []):
            if dd != depth:
                t_d = train_screener(Xtr, ytr_e, dd, min_leaf=min_leaf, seed=seed)
                run_variant(f"abl_depth_{dd}", tree_=t_d)
        # uncertified plug-in rule on the same calibration data (longest prefix with empirical risks within budget)
        rp = make_router()
        jp = plugin_router(rp, leaves_of(tree, "cal_a"), yhat["cal_a"], d["cal_a"]["y"], leaves_of(tree, "cal_b"),
                           yhat["cal_b"], d["cal_b"]["y"])
        variants["abl_plugin_uncertified"] = {"j_hat": int(jp), "realised": realised_router(
            rp, leaves_of(tree, "test"), yhat["test"], yte, benign)}
    # ---------------------------------------------------------------- guarantee validation by re-splitting
    val = oc.get("validation", {"R": 200})
    lpool = np.concatenate([leaves_of(tree, "cal_b"), leaves_of(tree, "test")])
    ypool = np.concatenate([d["cal_b"]["y"], yte])
    epool = np.concatenate([yhat["cal_b"], yhat["test"]])
    la = leaves_of(tree, "cal_a")
    entry["validation"] = {}
    n_cal_default = len(d["cal_b"]["y"])
    for n_cal in val.get("n_cal", ["default"]):
        n_cal = n_cal_default if n_cal == "default" else int(min(n_cal, n_cal_default))
        t0 = time.time()
        agg, rows = resplit_validation_router(make_router, la, yhat["cal_a"], d["cal_a"]["y"], lpool, epool, ypool,
                                              benign, n_cal, val.get("R", 200), seed=seed, starts=starts)
        agg["exit_rates"] = [float(r_["exit_rate"]) for r_ in rows]
        agg["cons_values"] = [float(r_["cons"]) for r_ in rows]
        agg["miss_values"] = [float(r_["miss"]) for r_ in rows]
        agg["recall_excess_values"] = [float(r_["recall_worst_excess"]) for r_ in rows]
        agg["recall_worst_loss_values"] = [float(r_["recall_worst_loss"]) for r_ in rows]
        agg["seconds"] = time.time() - t0
        entry["validation"][str(n_cal)] = agg
        log(seed, ename, "validation n_cal", n_cal, {k: agg[k] for k in ("exit_rate", "viol_any", "viol_cons", "viol_recall", "seconds")})
    agg, rows = resplit_validation_plugin(make_router, la, yhat["cal_a"], d["cal_a"]["y"], lpool, epool, ypool, benign,
                                          n_cal_default, val.get("R", 200), seed=seed)
    agg["exit_rates"] = [float(r_["exit_rate"]) for r_ in rows]
    agg["cons_values"] = [float(r_["cons"]) for r_ in rows]
    entry["validation_plugin"] = agg
    log(seed, ename, "plug-in violation frequency", agg["viol_any"])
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
        idx = np.sort(np.random.default_rng(seed).permutation(len(d["cal_b"]["y"]))[: min(n, len(d["cal_b"]["y"]))])
        r_, _, v = run_variant(f"calsize_{n}", cal_idx=idx)
        entry["calibration_size"][str(n)] = {"n": int(len(idx)), "chosen_start": v["chosen_start"], **v["realised"]}
        variants.pop(f"calsize_{n}", None)
    # ---------------------------------------------------------------- drift: source vs target calibration
    if "cal_b_src" in d:
        run_variant("drift_source_calibrated", cal_b_key="cal_b_src")
        run_variant("drift_target_labelfree", use_labels=False)
        run_variant("drift_source_labelfree", use_labels=False, cal_b_key="cal_b_src")
        entry["drift_recal_n"] = {}
        for n in oc.get("recal_n", [500, 1000, 2000, 5000, 10000]):
            idx = np.sort(np.random.default_rng(seed).choice(len(d["cal_b"]["y"]), min(n, len(d["cal_b"]["y"])), replace=False))
            r_, _, v = run_variant(f"recal_{n}", use_labels=False, cal_idx=idx)
            entry["drift_recal_n"][str(n)] = {"chosen_start": v["chosen_start"], **v["realised"]}
            variants.pop(f"recal_{n}", None)
    return entry, variants


if __name__ == "__main__":
    for s in CFG["seeds"]:
        try:
            run_seed(int(s))
        except Exception:
            log("seed", s, "FAILED", traceback.format_exc())
    log("done")
