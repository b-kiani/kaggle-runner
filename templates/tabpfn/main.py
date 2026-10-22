"""Stage T (GPU kernel): TabPFN-v2 on the shared stratified test subsample, every seed of one dataset.

TabPFN-v2 is an in-context learner: 'fitting' stores a stratified context drawn from the train split
(capped at the model's design limit) and inference attends from each test flow to that context. Many-class
problems use the official error-correcting-output-code wrapper. The whole subsample is predicted in one
call so that the wrapper fits its per-code contexts once. Cost is reported as GPU wall time per flow.
"""
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from setup_env import ensure  # noqa: E402
PKG_VERSIONS = ensure(["tabpfn", "tabpfn_extensions", "threadpoolctl"])

import numpy as np  # noqa: E402

from common import environment, log, out_dir, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
from metrics import detection_report  # noqa: E402
import models as M  # noqa: E402
from registry import test_subsample  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "tabpfn_config.json")))
DS = CFG["dataset"]


def run_seed(seed):
    tag = os.path.join(DS, f"seed{seed}")
    seed_everything(seed)
    d = D.load(DS, seed, CFG.get("caps"), pool_mode=CFG.get("pool_mode", "native"))
    classes, benign = d["classes"], d["benign_index"]
    K = len(classes)
    yte = d["test"]["y"]
    sub = test_subsample(yte, CFG.get("test_sub_per_class", 200), seed)
    Xs, ys = d["test"]["X"][sub], yte[sub]
    m = M.TabPFNv2(**CFG.get("kwargs", {}))
    t0 = time.time()
    m.fit(d["train"]["X"], d["train"]["y"], None, None, K, seed=seed)
    fit_s = time.time() - t0
    import torch
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.time()
    mode = "single_call"
    try:
        P = m.predict_proba_all(Xs)
    except RuntimeError as exc:  # GPU memory: fall back to chunks (re-fits the per-code contexts per chunk)
        log(seed, "single-call prediction failed, chunking:", str(exc)[:200])
        torch.cuda.empty_cache()
        mode = "chunked_2048"
        t0 = time.time()
        P = m.predict_proba(Xs)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    pred_s = time.time() - t0
    p = np.argmax(P, 1)
    res = {"fit_seconds": fit_s, "predict_seconds": pred_s, "n_sub": int(len(sub)), "predict_mode": mode,
           "us_per_flow_gpu": pred_s / len(sub) * 1e6, "device": "gpu" if torch.cuda.is_available() else "cpu",
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "context": m.context, "n_estimators": m.n_estimators, "version": getattr(m, "version_info", None),
           "report_sub": detection_report(ys, p, classes, benign_index=benign)}
    save_json({**environment(), "packages": PKG_VERSIONS, "config": CFG}, tag, "t_run_info.json")
    save_json(res, tag, "t_results.json")
    np.savez_compressed(os.path.join(out_dir(tag), "t_preds.npz"), sub=sub.astype(np.int32),
                        pred=p.astype(np.int16))
    log(seed, f"TabPFN-v2 sub F1={res['report_sub']['macro_f1']:.4f} {res['us_per_flow_gpu']:.0f} us/flow "
              f"({pred_s:.0f}s for {len(sub)})")


if __name__ == "__main__":
    for s in CFG["seeds"]:
        try:
            run_seed(int(s))
        except Exception:
            log("seed", s, "FAILED", traceback.format_exc())
    log("done")
