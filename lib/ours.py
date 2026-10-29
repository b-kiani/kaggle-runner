"""The proposed detector: a certified fast path (distilled screener + certified exit set) and a specialist
for the traffic the fast path defers.

Pipeline (all fitted on the training split except the exit set, certified on the calibration splits):
  1. reference expert f_R (vector-leaf gradient boosting), early-stopped - defines the guarantee;
  2. screener T: decision tree distilled from f_R's predictions on the training split;
  3. exit set S: leaves of T certified against f_R (Learn-then-Test, certified.CertifiedRouter);
  4. specialist f_D: trained on the training flows whose leaf is NOT in S (the cascade principle of
     Viola-Jones: a later stage is trained on what the earlier stage passes on), with the classes present.
Deployed detector: T and S answer the flows that reach an exit leaf; f_D answers the rest. f_R is not
deployed; the guarantee bounds how far the fast path's answers may deviate from f_R's.
"""
import os
import pickle

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from certified import DEFAULT_STARTS, CertifiedRouter


def fit_screener(Xtr, target, depth=30, min_leaf=5, seed=0):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_leaf, random_state=seed).fit(Xtr, target)


def certify(tree, leaves, yref, y, benign, budgets, starts=DEFAULT_STARTS, secure=False, use_labels=True, seed=0,
            cal_b_key="cal_b", pvalue="binom", cal_idx=None):
    """Certify the exit set of `tree` against the reference predictions `yref` (dict split -> labels).
    leaves: dict split -> leaf ids of `tree`. Returns the fitted router and the certification result."""
    r = CertifiedRouter(tree, benign_index=benign, delta=budgets["delta"], eps_miss=budgets["eps_miss"],
                        eps_cons=budgets["eps_cons"], eps_recall=budgets["eps_recall"] if use_labels else None,
                        secure=secure, pvalue=pvalue)
    lb, eb, yb = leaves[cal_b_key], yref[cal_b_key], y[cal_b_key] if use_labels else None
    if cal_idx is not None:
        lb, eb, yb = lb[cal_idx], eb[cal_idx], (None if yb is None else yb[cal_idx])
    res = r.fit_multistart_leaves(leaves["cal_a"], yref["cal_a"], y["cal_a"] if use_labels else None, lb, eb, yb,
                                  starts=starts, split_seed=seed)
    return r, res


class Specialist:
    """Vector-leaf XGBoost trained on deferred traffic only, over the classes present in it."""

    def __init__(self, n_estimators=2000, lr=0.1, max_depth=8, early=50, min_class_flows=2):
        self.kw = dict(n_estimators=n_estimators, lr=lr, max_depth=max_depth, early=early,
                       multi_strategy="multi_output_tree")
        self.min_class_flows = min_class_flows

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        import models as M
        cls, cnt = np.unique(ytr, return_counts=True)
        self.keep_ = cls[cnt >= self.min_class_flows].astype(np.int64)
        remap = np.full(n_classes, -1, dtype=np.int64)
        remap[self.keep_] = np.arange(len(self.keep_))
        mtr = remap[ytr] >= 0
        mva = remap[yva] >= 0
        self.n_train_, self.n_val_ = int(mtr.sum()), int(mva.sum())
        self.m = M.XGB(**self.kw).fit(Xtr[mtr], remap[ytr[mtr]], Xva[mva], remap[yva[mva]], len(self.keep_), seed=seed)
        self.rounds_ = int(self.m.m.best_iteration) + 1
        return self

    def predict(self, X):
        return self.keep_[np.argmax(self.m.predict_proba(X), axis=1)]

    def cpu_predict_fn(self):
        f = self.m.cpu_predict_fn()
        keep = self.keep_

        def g(X):
            return keep[f(X)]
        return g

    def to_cpu(self):
        self.m.to_cpu()
        return self

    def size_bytes(self):
        return self.m.size_bytes()

    def complexity(self):
        return {**self.m.complexity(), "classes": int(len(self.keep_)), "train_flows": self.n_train_,
                "val_flows": self.n_val_}


def deferred(router, leaf):
    return ~router.exit_mask_[leaf]


def cascade_predict(router, leaf, slow_pred):
    """Final labels given leaf ids and the slow path's labels for every flow (only deferred ones are used)."""
    ex = router.exit_mask_[leaf]
    return np.where(ex, router.leaf_class_[leaf], slow_pred), ex


def cascade_cpu_fn(router, tree, slow_cpu_fn):
    """Single-thread inference of the deployed detector on a batch."""
    mask, lc = router.exit_mask_, router.leaf_class_

    def f(X):
        leaf = tree.apply(X)
        ex = mask[leaf]
        out = lc[leaf].copy()
        d = ~ex
        if d.any():
            out[d] = slow_cpu_fn(X[d])
        return out
    return f


def save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)
