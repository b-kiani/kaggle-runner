"""Model registry and shared helpers so every stage builds models and subsamples identically."""
import numpy as np

import models as M

CTORS = {
    "DecisionTree": M.DT,
    "RandomForest": M.RF,
    "XGBoost": M.XGB,
    "LightGBM": M.LGBM,
    "CatBoost": M.CatBoost,
    "MLP": M.MLP,
    "TabM": M.TabM,
    "RealMLP": M.RealMLP,
    "TabPFN-v2": M.TabPFNv2,
    "EarlyExit-DNN": M.EarlyExitDNN,
    # vector-leaf XGBoost: one multi-output tree per round instead of one tree per class per round
    "XGBvec": lambda **kw: M.XGB(**{"multi_strategy": "multi_output_tree", **kw}),
}


def family_classes(classes):
    """Classes handled by the first stage of the two-stage baseline: DDoS classes, or flood
    techniques when labels carry no DDoS prefix (CIC IIoT 2025)."""
    fam = [i for i, c in enumerate(classes) if "ddos" in c.lower()]
    if not fam:
        fam = [i for i, c in enumerate(classes) if "flood" in c.lower()]
    return fam


def make_model(name, d, model_kwargs=None):
    kw = (model_kwargs or {}).get(name, {})
    if name == "TwoStage-DT-Ens":
        return M.TwoStage(family_classes=family_classes(d["classes"]), **kw)
    base = name.split("@")[0]  # "CatBoost@d8" style variants share a constructor
    return CTORS[base](**kw)


def test_subsample(y_test, per_class, seed):
    """Stratified test subsample shared by all methods (TabPFN is evaluated on it): up to
    `per_class` random test vectors of every class."""
    rng = np.random.default_rng(10_000 + seed)
    idx = []
    for c in np.unique(y_test):
        ii = np.flatnonzero(y_test == c)
        idx.append(rng.choice(ii, min(len(ii), per_class), replace=False))
    return np.sort(np.concatenate(idx))
