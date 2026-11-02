"""Stage G (GPU kernel): train the GPU-accelerated models for one dataset and every seed.

For each seed: fit the configured models on the train split (early stopping on val), predict the full
test split and the shared stratified test subsample, and save each fitted model (moved to CPU) so the
CPU stage can time every method on one machine. Models whose CPU cost depends only on architecture
(RealMLP) are not pickled; the CPU stage times an architecture twin instead.

Outputs: /kaggle/working/<dataset>/seed<k>/{g_results.json, g_preds.npz, models/<name>.pkl}
"""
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

from common import environment, log, out_dir, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
from metrics import confusion, detection_report  # noqa: E402
import models as M  # noqa: E402
import ours as O  # noqa: E402
from registry import make_model, test_subsample  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "gstage_config.json")))
M.set_weighting(CFG.get("weighting", "none"))
DS = CFG["dataset"]
NO_PICKLE = {"RealMLP"}


def run_seed(seed):
    tag = os.path.join(DS, f"seed{seed}")
    seed_everything(seed)
    d = D.load(DS, seed, CFG.get("caps"), pool_mode=CFG.get("pool_mode", "native"))
    classes, benign = d["classes"], d["benign_index"]
    K = len(classes)
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xte, yte, cte = d["test"]["X"], d["test"]["y"], d["test"]["count"]
    sub = test_subsample(yte, CFG.get("test_sub_per_class", 200), seed)
    save_json({**environment(), "packages": PKG_VERSIONS, "config": CFG, "splits": D.summary(d)}, tag, "g_run_info.json")
    mdir = os.path.join(out_dir(tag), "models")
    os.makedirs(mdir, exist_ok=True)
    results, preds, fitted = {}, {}, {}
    for name in CFG["models"]:
        try:
            log(seed, "fit", name)
            m = make_model(name, d, CFG.get("model_kwargs", {}))
            t0 = time.time()
            m.fit(Xtr, ytr, Xva, yva, K, seed=seed)
            train_s = time.time() - t0
            p = m.predict(Xte)
            res = {"train_seconds": train_s, "train_device": "gpu" if M._device() == "cuda" else "cpu",
                   "size_bytes": m.size_bytes(), "complexity": m.complexity(), "info": getattr(m, "info", None),
                   "report": detection_report(yte, p, classes, benign_index=benign),
                   "report_natural": detection_report(yte, p, classes, benign_index=benign, sample_weight=cte),
                   "report_sub": detection_report(yte[sub], p[sub], classes, benign_index=benign),
                   "confusion": confusion(yte, p, K)}
            for extra in ("exit_rate", "stage1_exit_rate"):
                if hasattr(m, extra):
                    res[extra] = getattr(m, extra)(Xte)
                    # per-class rates give the expected cost under any class mix (e.g. benign-dominant)
                    res[extra + "_per_class"] = {classes[k]: getattr(m, extra)(Xte[yte == k]) for k in np.unique(yte)}
            preds[name] = p.astype(np.int16)
            if name == (CFG.get("ours_g") or {}).get("reference"):
                fitted[name] = m
            if name not in NO_PICKLE:
                m.to_cpu()
                with open(os.path.join(mdir, f"{name}.pkl"), "wb") as f:
                    pickle.dump(m, f, protocol=pickle.HIGHEST_PROTOCOL)
            results[name] = res
            log(seed, name, f"F1={res['report']['macro_f1']:.4f} sub={res['report_sub']['macro_f1']:.4f} train={train_s:.0f}s")
        except Exception:
            results[name] = {"error": traceback.format_exc()}
            log(seed, name, "FAILED", traceback.format_exc()[-2000:])
        save_json(results, tag, "g_results.json")
        np.savez_compressed(os.path.join(out_dir(tag), "g_preds.npz"), sub=sub.astype(np.int32), **preds)
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    oc = CFG.get("ours_g")
    if oc and oc.get("reference") in fitted:
        try:
            results["Ours"] = run_ours_g(seed, d, sub, fitted[oc["reference"]], oc, tag)
        except Exception:
            results["Ours"] = {"error": traceback.format_exc()}
            log(seed, "ours", "FAILED", traceback.format_exc()[-3000:])
        save_json(results, tag, "g_results.json")


def run_ours_g(seed, d, sub, ref, oc, tag):
    """Screener distilled from the reference expert, exit sets certified against it (main and secure
    policies), and one specialist per policy trained on the training flows that policy defers."""
    classes, benign = d["classes"], d["benign_index"]
    K = len(classes)
    Xtr, ytr, Xva, yva = d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"]
    Xte, yte, cte = d["test"]["X"], d["test"]["y"], d["test"]["count"]
    odir = os.path.join(out_dir(tag), "ours")
    os.makedirs(odir, exist_ok=True)
    splits = [s_ for s_ in ("train", "val", "cal_a", "cal_b", "cal_b_src", "test") if s_ in d]
    t0 = time.time()
    yref = {s_: np.asarray(ref.predict(d[s_]["X"])).astype(np.int64) for s_ in splits}
    np.savez_compressed(os.path.join(odir, "ref_preds.npz"), **{s_: yref[s_].astype(np.int16) for s_ in splits})
    out = {"reference_predict_seconds": time.time() - t0,
           "reference_report": detection_report(yte, yref["test"], classes, benign_index=benign)}
    t0 = time.time()
    tree = O.fit_screener(Xtr, yref["train"], oc["depth"], oc["min_leaf"], seed)
    out["screener_seconds"] = time.time() - t0
    out["screener"] = {"leaves": int(tree.get_n_leaves()), "depth": int(tree.get_depth()), "nodes": int(tree.tree_.node_count)}
    O.save(tree, os.path.join(odir, "screener.pkl"))
    leaves = {s_: tree.apply(d[s_]["X"]) for s_ in splits}
    y = {s_: d[s_]["y"] for s_ in splits}
    for key, secure in (("certified", False), ("certified_secure", True)):
        t0 = time.time()
        starts = tuple(tuple(x) for x in oc["starts"]) if oc.get("starts") else O.DEFAULT_STARTS
        r, res = O.certify(tree, leaves, yref, y, benign, oc["budgets"], starts=starts, secure=secure, seed=seed)
        cert_s = time.time() - t0
        dtr, dva = O.deferred(r, leaves["train"]), O.deferred(r, leaves["val"])
        t0 = time.time()
        spec = O.Specialist(**oc["specialist"]).fit(Xtr, ytr, Xva, yva, K, dtr, dva, seed=seed, reference=ref)
        spec_s = time.time() - t0
        dte = O.deferred(r, leaves["test"])
        slow = yref["test"].copy()
        if dte.any():
            slow[dte] = spec.predict(Xte[dte])
        final, ex = O.cascade_predict(r, leaves["test"], slow)
        final_ref, _ = O.cascade_predict(r, leaves["test"], yref["test"])
        out[key] = {"chosen_start": r.chosen_mode_, "multistart": r.multistart_info_, "j_hat": int(res.j_hat),
                    "stop": res.stop, "budgets": res.budgets, "certify_seconds": cert_s,
                    "exit_rate": float(ex.mean()), "exit_rate_natural": float((ex * cte).sum() / cte.sum()),
                    "exit_rate_cal_b": float(r.exit_mask_[leaves["cal_b"]].mean()),
                    "specialist": {"train_seconds": spec_s, "rounds": spec.rounds_, **spec.complexity()},
                    "report": detection_report(yte, final, classes, benign_index=benign),
                    "report_natural": detection_report(yte, final, classes, benign_index=benign, sample_weight=cte),
                    "report_sub": detection_report(yte[sub], final[sub], classes, benign_index=benign),
                    "report_reference_slow_path": detection_report(yte, final_ref, classes, benign_index=benign)}
        O.save(r, os.path.join(odir, f"router_{key}.pkl"))
        spec.to_cpu()
        O.save(spec, os.path.join(odir, f"spec_{key}.pkl"))
        log(seed, "ours", key, f"exit={ex.mean():.3f} F1={out[key]['report']['macro_f1']:.4f} "
                               f"(reference slow path {out[key]['report_reference_slow_path']['macro_f1']:.4f}, "
                               f"reference {out['reference_report']['macro_f1']:.4f}) specialist rounds={spec.rounds_} "
                               f"start={r.chosen_mode_}")
    return out


if __name__ == "__main__":
    for s in CFG["seeds"]:
        try:
            run_seed(int(s))
        except Exception:
            log("seed", s, "FAILED", traceback.format_exc())
    log("done")
