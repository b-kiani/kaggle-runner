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
    """Slow-path model for the deferred traffic (vector-leaf XGBoost, native API).

    kind="scratch":  trained only on the deferred training flows, over the classes present in them;
    kind="warm":     the first `prefix_rounds` rounds of the reference expert, boosting then continued on the
                     deferred training flows (keeps what the reference learnt from all the data);
    kind="weighted": trained on all training flows with the flows the fast path answers down-weighted.
    Early stopping on the deferred validation flows; n_estimators caps the total number of rounds."""

    def __init__(self, kind="scratch", n_estimators=2000, lr=0.1, max_depth=8, early=50, min_class_flows=2,
                 prefix_rounds=100, w_exit=0.2):
        self.kind, self.n_estimators, self.lr, self.max_depth, self.early = kind, int(n_estimators), lr, max_depth, early
        self.min_class_flows, self.prefix_rounds, self.w_exit = min_class_flows, int(prefix_rounds), w_exit

    def _params(self, K, seed, dev):
        return {"objective": "multi:softprob", "num_class": K, "tree_method": "hist", "device": dev,
                "multi_strategy": "multi_output_tree", "max_depth": self.max_depth, "eta": self.lr,
                "eval_metric": "mlogloss", "seed": seed, "max_bin": 256}

    def fit(self, Xtr, ytr, Xva, yva, n_classes, defer_tr, defer_va, seed=0, reference=None):
        import xgboost as xgb
        import models as M
        dev = "cuda" if M._device() == "cuda" else "cpu"
        self.base_rounds_ = 0
        self.keep_ = np.arange(n_classes, dtype=np.int64)
        if self.kind == "scratch":
            cls, cnt = np.unique(ytr[defer_tr], return_counts=True)
            self.keep_ = cls[cnt >= self.min_class_flows].astype(np.int64)
            remap = np.full(n_classes, -1, dtype=np.int64)
            remap[self.keep_] = np.arange(len(self.keep_))
            mtr, mva = defer_tr & (remap[ytr] >= 0), defer_va & (remap[yva] >= 0)
            dtr = xgb.DMatrix(Xtr[mtr], label=remap[ytr[mtr]])
            dva = xgb.DMatrix(Xva[mva], label=remap[yva[mva]])
            K, prefix = len(self.keep_), None
        elif self.kind == "warm":
            rb = reference.m.get_booster()
            self.base_rounds_ = min(self.prefix_rounds, int(reference.m.best_iteration) + 1)
            prefix = rb[0:self.base_rounds_]
            dtr = xgb.DMatrix(Xtr[defer_tr], label=ytr[defer_tr])
            dva = xgb.DMatrix(Xva[defer_va], label=yva[defer_va])
            K = n_classes
        else:
            dtr = xgb.DMatrix(Xtr, label=ytr, weight=np.where(defer_tr, 1.0, self.w_exit))
            dva = xgb.DMatrix(Xva, label=yva, weight=np.where(defer_va, 1.0, self.w_exit))
            K, prefix = n_classes, None
        self.n_train_, self.n_val_ = int(dtr.num_row()), int(dva.num_row())
        n_new = max(1, self.n_estimators - self.base_rounds_)
        try:
            self.b = xgb.train(self._params(K, seed, dev), dtr, num_boost_round=n_new, evals=[(dva, "val")],
                               early_stopping_rounds=self.early, verbose_eval=False, xgb_model=prefix)
        except Exception:
            if dev != "cuda":
                raise
            self.b = xgb.train(self._params(K, seed, "cpu"), dtr, num_boost_round=n_new, evals=[(dva, "val")],
                               early_stopping_rounds=self.early, verbose_eval=False, xgb_model=prefix)
        self.rounds_ = int(self.b.best_iteration) + 1
        self.b.set_param({"device": "cpu"})
        return self

    def _margin(self, b, X):
        return b.inplace_predict(np.asarray(X, np.float32), iteration_range=(0, self.rounds_), predict_type="margin")

    def predict(self, X):
        self.b.set_param({"device": "cpu", "nthread": os.cpu_count() or 1})
        return self.keep_[np.argmax(self._margin(self.b, X), axis=1)]

    def cpu_predict_fn(self):
        b = self.b.copy()
        b.set_param({"nthread": 1, "device": "cpu"})
        keep, T = self.keep_, self.rounds_

        def g(X):
            return keep[np.argmax(b.inplace_predict(X, iteration_range=(0, T), predict_type="margin"), axis=1)]
        return g

    def to_cpu(self):
        self.b.set_param({"device": "cpu"})
        return self

    def size_bytes(self):
        return len(self.b.save_raw())

    def complexity(self):
        return {"kind": self.kind, "rounds": self.rounds_, "base_rounds": self.base_rounds_,
                "classes": int(len(self.keep_)), "train_flows": self.n_train_, "val_flows": self.n_val_,
                "lr": self.lr, "max_depth": self.max_depth}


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
