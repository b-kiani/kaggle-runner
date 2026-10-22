"""Smoke test of all model wrappers on synthetic data (GPU)."""
import os, sys, time, traceback
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from setup_env import ensure
print(ensure(), flush=True)
import numpy as np
from sklearn.datasets import make_classification
from common import environment, log, save_json
from bench import time_predict
from metrics import detection_report
import models as M

X, y = make_classification(n_samples=40000, n_features=30, n_informative=15, n_classes=14, n_clusters_per_class=1,
                           weights=None, class_sep=1.5, random_state=0)
X = X.astype(np.float32)
tr, va, te = slice(0, 28000), slice(28000, 32000), slice(32000, None)
names = [f"c{i}" for i in range(14)]
res = {"env": environment()}
for name, ctor in [("MLP", lambda: M.MLP(epochs=5)), ("TabM", lambda: M.TabM(epochs=5)),
                   ("EarlyExit-DNN", lambda: M.EarlyExitDNN()), ("RealMLP", lambda: M.RealMLP(n_epochs=8)),
                   ("TabPFN-v2", lambda: M.TabPFNv2(context=3000, n_estimators=1)),
                   ("XGBoost", lambda: M.XGB(n_estimators=100)), ("TwoStage", lambda: M.TwoStage(family_classes=[1, 2, 3]))]:
    try:
        t0 = time.time()
        m = ctor().fit(X[tr], y[tr], X[va], y[va], 14, seed=0)
        ft = time.time() - t0
        p = m.predict(X[te][:3000])
        rep = detection_report(y[te][:3000], p, names, benign_index=0)
        fn = m.cpu_predict_fn() if name != "TabPFN-v2" else m.predict
        tim = time_predict(fn, X[te], n_single=10, n_batches=3, batch=256 if name == "TabPFN-v2" else 1024)
        res[name] = {"fit_s": ft, "macro_f1": rep["macro_f1"], "timing": tim, "size": m.size_bytes(), "cx": m.complexity()}
        log(name, res[name])
    except Exception:
        res[name] = {"error": traceback.format_exc()}
        log(name, "FAILED", traceback.format_exc())
    save_json(res, "nn_smoke.json")
