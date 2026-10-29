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
    results, preds = {}, {}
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


if __name__ == "__main__":
    for s in CFG["seeds"]:
        try:
            run_seed(int(s))
        except Exception:
            log("seed", s, "FAILED", traceback.format_exc())
    log("done")
