"""Baseline and component models with one interface.

Every model:  fit(Xtr, ytr, Xva, yva, n_classes, seed) -> self
              predict_proba(X) -> (n, K) ; predict(X) -> (n,)
              cpu_predict_fn() -> callable(X) -> labels, pinned to CPU / 1 thread (for timing)
              size_bytes() -> serialized size ; complexity() -> dict
Class imbalance is handled the same way everywhere: inverse-frequency sample/class weights.
"""
from __future__ import annotations

import io
import json
import math
import os
import pickle
import tempfile
import time

import numpy as np
from sklearn.preprocessing import QuantileTransformer
from sklearn.utils.class_weight import compute_sample_weight

from common import log

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # torch optional for tree-only runs
    torch = None


# ---------------------------------------------------------------- class-imbalance handling (one switch for all)
WEIGHTING = "balanced"   # "balanced": inverse-frequency weights in every learner; "none": library defaults


def set_weighting(mode: str):
    global WEIGHTING
    assert mode in ("balanced", "none")
    WEIGHTING = mode


def _sw(y):
    """Per-sample weights (or None) under the current weighting mode."""
    return compute_sample_weight("balanced", y) if WEIGHTING == "balanced" else None


def _cw(kind="balanced"):
    """sklearn class_weight argument under the current weighting mode."""
    return kind if WEIGHTING == "balanced" else None


def _pickle_size(obj) -> int:
    buf = io.BytesIO()
    pickle.dump(obj, buf, protocol=pickle.HIGHEST_PROTOCOL)
    return buf.getbuffer().nbytes


def _device():
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


class Base:
    name = "base"

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def to_cpu(self):
        """Move every torch module/tensor attribute to the CPU (before pickling a GPU-trained model)."""
        if torch is None:
            return self
        for k, v in list(vars(self).items()):
            if isinstance(v, nn.Module):
                setattr(self, k, v.to("cpu").eval())
            elif isinstance(v, torch.Tensor):
                setattr(self, k, v.cpu())
            elif isinstance(v, (list, tuple)) and v and all(isinstance(t, torch.Tensor) for t in v):
                setattr(self, k, type(v)(t.cpu() for t in v))
        return self

    def cpu_predict_fn(self):
        return self.predict

    def complexity(self):
        return {}


# ============================================================================ trees
class XGB(Base):
    name = "XGBoost"

    def __init__(self, n_estimators=2000, lr=0.1, max_depth=8, early=50, multi_strategy="one_output_per_tree"):
        self.p = dict(n_estimators=n_estimators, learning_rate=lr, max_depth=max_depth, early=early,
                      multi_strategy=multi_strategy)

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        import xgboost as xgb
        dev = "cuda" if _device() == "cuda" else "cpu"
        self.m = self._make(xgb, dev, n_classes, seed)
        self.weighting = WEIGHTING
        sw_va = _sw(yva)
        try:
            self.m.fit(Xtr, ytr, sample_weight=_sw(ytr), eval_set=[(Xva, yva)],
                       sample_weight_eval_set=[sw_va] if sw_va is not None else None, verbose=False)
        except Exception as exc:
            if dev != "cuda":
                raise
            # e.g. vector-leaf trees without GPU support in this build: train on the CPU instead
            log("XGBoost GPU training failed, using CPU:", str(exc)[:200])
            self.m = self._make(xgb, "cpu", n_classes, seed)
            self.m.fit(Xtr, ytr, sample_weight=_sw(ytr), eval_set=[(Xva, yva)],
                       sample_weight_eval_set=[sw_va] if sw_va is not None else None, verbose=False)
        self.train_device = str(self.m.get_params().get("device"))
        self.m.set_params(device="cpu", n_jobs=1)
        return self

    def _make(self, xgb, dev, n_classes, seed):
        return xgb.XGBClassifier(
            n_estimators=self.p["n_estimators"], learning_rate=self.p["learning_rate"],
            max_depth=self.p["max_depth"], tree_method="hist", device=dev, objective="multi:softprob",
            num_class=n_classes, eval_metric="mlogloss", early_stopping_rounds=self.p["early"],
            random_state=seed, n_jobs=-1, max_bin=256, multi_strategy=self.p["multi_strategy"])

    def predict_proba(self, X):
        """Bulk prediction (all cores); timing uses cpu_predict_fn (one thread)."""
        b = self.m.get_booster()
        b.set_param({"nthread": os.cpu_count() or 1, "device": "cpu"})
        it = (0, int(self.m.best_iteration) + 1) if getattr(self.m, "best_iteration", None) is not None else (0, 0)
        return np.asarray(b.inplace_predict(np.asarray(X, dtype=np.float32), iteration_range=it))

    def cpu_predict_fn(self):
        """XGBoost's in-place predictor (no DMatrix construction), single thread, CPU, on a private copy
        of the booster so that bulk predictions elsewhere keep using all cores."""
        b = self.m.get_booster().copy()
        b.set_param({"nthread": 1, "device": "cpu"})
        it = (0, int(self.m.best_iteration) + 1) if getattr(self.m, "best_iteration", None) is not None else (0, 0)

        def f(X):
            # argmax of the raw margins = argmax of the probabilities (softmax is monotone); skips the softmax
            return np.argmax(b.inplace_predict(X, iteration_range=it, predict_type="margin"), axis=1)
        return f

    def complexity(self):
        b = self.m.get_booster()
        out = {"best_iteration": int(getattr(self.m, "best_iteration", -1) or -1),
               "max_depth": self.p["max_depth"], "multi_strategy": self.p["multi_strategy"]}
        try:
            trees = b.trees_to_dataframe()
            out.update({"trees": int(trees["Tree"].nunique()), "nodes": int(len(trees))})
        except Exception:  # vector-leaf trees cannot be dumped to a dataframe
            cfg = json.loads(b.save_config())
            out["trees"] = int(cfg["learner"]["gradient_booster"]["gbtree_model_param"]["num_trees"])
        return out

    def size_bytes(self):
        return len(self.m.get_booster().save_raw("ubj"))


class CatBoost(Base):
    """CatBoost multiclass: ONE oblivious tree per boosting round with K-dimensional leaf values, so
    inference cost grows with the number of rounds, not rounds x classes (unlike one-vs-all GBDTs)."""
    name = "CatBoost"

    def __init__(self, iterations=3000, lr=0.15, depth=6, early=100, border_count=254, l2=3.0):
        self.p = dict(iterations=iterations, lr=lr, depth=depth, early=early, border_count=border_count, l2=l2)

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        from catboost import CatBoostClassifier, Pool
        gpu = _device() == "cuda"
        params = dict(loss_function="MultiClass", iterations=self.p["iterations"], depth=self.p["depth"],
                      learning_rate=self.p["lr"], l2_leaf_reg=self.p["l2"], border_count=self.p["border_count"],
                      random_seed=seed, verbose=0, od_type="Iter", od_wait=self.p["early"], use_best_model=True,
                      task_type="GPU" if gpu else "CPU", thread_count=-1, allow_writing_files=False)
        if gpu:
            params["devices"] = "0"
        self.m = CatBoostClassifier(**params)
        self.weighting = WEIGHTING
        self.m.fit(Pool(Xtr, ytr, weight=_sw(ytr)), eval_set=Pool(Xva, yva, weight=_sw(yva)))
        self.classes_ = np.asarray(self.m.classes_).astype(np.int64)
        self.K = n_classes
        self.info = {"device": "gpu" if gpu else "cpu", "best_iteration": int(self.m.get_best_iteration() or -1),
                     "tree_count": int(self.m.tree_count_)}
        return self

    def predict_proba(self, X):
        P = self.m.predict_proba(np.asarray(X, dtype=np.float32))
        return _expand(P, self.classes_, self.K)

    def predict(self, X):
        raw = self.m.predict(np.asarray(X, dtype=np.float32), prediction_type="RawFormulaVal")
        return self.classes_[np.argmax(raw, axis=1)]

    def cpu_predict_fn(self):
        m, cl = self.m, self.classes_

        def f(X):
            return cl[np.argmax(m.predict(X, prediction_type="RawFormulaVal", thread_count=1), axis=1)]
        return f

    def to_cpu(self):
        """Re-load the fitted model into a plain CPU CatBoostClassifier (drops GPU training parameters)."""
        from catboost import CatBoostClassifier
        with tempfile.TemporaryDirectory() as td:
            f = os.path.join(td, "m.cbm")
            self.m.save_model(f)
            m2 = CatBoostClassifier()
            m2.load_model(f)
        self.m = m2
        return self

    def complexity(self):
        return {"trees": int(self.m.tree_count_), "depth": self.p["depth"],
                "leaf_values": int(self.m.tree_count_ * (2 ** self.p["depth"]) * self.K),
                "best_iteration": int(self.m.get_best_iteration() or -1)}

    def size_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            f = os.path.join(td, "m.cbm")
            self.m.save_model(f)
            return os.path.getsize(f)


class LGBM(Base):
    name = "LightGBM"

    def __init__(self, n_estimators=2000, lr=0.05, num_leaves=63, early=50):
        self.p = dict(n_estimators=n_estimators, learning_rate=lr, num_leaves=num_leaves, early=early)

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        import lightgbm as lgb
        self.m = lgb.LGBMClassifier(
            n_estimators=self.p["n_estimators"], learning_rate=self.p["learning_rate"],
            num_leaves=self.p["num_leaves"], objective="multiclass", class_weight=_cw(),
            random_state=seed, n_jobs=-1, verbose=-1)
        sw_va = _sw(yva)
        self.weighting = WEIGHTING
        self.m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_sample_weight=[sw_va] if sw_va is not None else None,
                   callbacks=[lgb.early_stopping(self.p["early"], verbose=False)])
        self.m.set_params(n_jobs=1)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(X, num_threads=os.cpu_count() or 1)

    def cpu_predict_fn(self):
        m = self.m

        def f(X):
            # raw scores: same argmax as the probabilities, without the softmax (as for XGBoost and CatBoost)
            return np.argmax(m.predict(X, num_threads=1, raw_score=True), axis=1)
        return f

    def complexity(self):
        d = self.m.booster_.dump_model()
        nodes = sum(t["num_leaves"] * 2 - 1 for t in d["tree_info"])
        return {"trees": len(d["tree_info"]), "nodes": int(nodes),
                "best_iteration": int(self.m.best_iteration_ or -1)}

    def size_bytes(self):
        return len(self.m.booster_.model_to_string().encode())


class RF(Base):
    name = "RandomForest"

    def __init__(self, n_estimators=100, max_depth=None, min_samples_leaf=1):
        self.p = dict(n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf)

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        from sklearn.ensemble import RandomForestClassifier
        self.m = RandomForestClassifier(class_weight=_cw("balanced_subsample"), n_jobs=-1, random_state=seed, **self.p)
        self.m.fit(Xtr, ytr)
        self.m.set_params(n_jobs=1)
        self.K = n_classes
        return self

    def predict_proba(self, X):
        return _expand(self.m.predict_proba(X), self.m.classes_, self.K)

    def complexity(self):
        nodes = sum(e.tree_.node_count for e in self.m.estimators_)
        depth = max(e.tree_.max_depth for e in self.m.estimators_)
        return {"trees": len(self.m.estimators_), "nodes": int(nodes), "max_depth": int(depth)}

    def size_bytes(self):
        return _pickle_size(self.m)


class DT(Base):
    name = "DecisionTree"

    def __init__(self, max_depth=None, min_samples_leaf=1, class_weight="auto"):
        self.p = dict(max_depth=max_depth, min_samples_leaf=min_samples_leaf, class_weight=class_weight)

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        from sklearn.tree import DecisionTreeClassifier
        p = dict(self.p)
        if p["class_weight"] == "auto":
            p["class_weight"] = _cw()
        self.m = DecisionTreeClassifier(random_state=seed, **p).fit(Xtr, ytr)
        self.K = n_classes
        return self

    def predict_proba(self, X):
        return _expand(self.m.predict_proba(X), self.m.classes_, self.K)

    def complexity(self):
        return {"nodes": int(self.m.tree_.node_count), "leaves": int(self.m.get_n_leaves()),
                "max_depth": int(self.m.get_depth())}

    def size_bytes(self):
        return _pickle_size(self.m)


def _expand(P, classes, K):
    if P.shape[1] == K:
        return P
    out = np.zeros((P.shape[0], K), dtype=P.dtype)
    out[:, classes] = P
    return out


# ============================================================================ neural nets (shared)
class _Prep:
    """Quantile normalisation to a standard normal, fitted on training data only (standard for
    tabular NNs). Fitting uses sklearn's QuantileTransformer; inference uses an equivalent
    per-feature linear interpolation onto precomputed normal scores, which avoids sklearn's
    per-call overhead (~10 ms per call) so that timing reflects the models, not the wrapper."""

    def fit(self, X, seed=0):
        from scipy.stats import norm
        X = np.asarray(X)
        # features that are constant on the training data carry no information (and break PLE bins)
        self.keep = np.flatnonzero(np.nanmax(X, 0) > np.nanmin(X, 0))
        X = X[:, self.keep]
        self.qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                      subsample=200_000, random_state=seed).fit(X)
        q = self.qt.quantiles_.T.astype(np.float64)          # (d, n_quantiles)
        refs = norm.ppf(np.clip(self.qt.references_, 1e-7, 1 - 1e-7))
        self.q = [np.ascontiguousarray(q[j]) for j in range(q.shape[0])]
        self.r = refs.astype(np.float64)
        return self

    def __call__(self, X):
        X = np.asarray(X)[:, self.keep]
        out = np.empty(X.shape, dtype=np.float32)
        for j, qj in enumerate(self.q):
            out[:, j] = np.interp(X[:, j], qj, self.r)
        return np.clip(out, -5, 5, out=out)


def _class_weights(y, K):
    if WEIGHTING != "balanced":
        return np.ones(K)
    cnt = np.bincount(y, minlength=K).astype(float)
    w = np.where(cnt > 0, cnt.sum() / (K * np.maximum(cnt, 1)), 0.0)
    return w / w[cnt > 0].mean()


def _train_torch(model, loss_fn, Xtr, ytr, Xva, yva, K, seed, epochs=100, bs=1024, lr=1e-3, wd=1e-4,
                 patience=8, eval_fn=None, max_minutes=60):
    """Generic AdamW training with early stopping on validation macro-F1."""
    from sklearn.metrics import f1_score
    dev = _device()
    torch.manual_seed(seed)
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    Xt = torch.tensor(Xtr, device=dev)
    yt = torch.tensor(ytr, device=dev, dtype=torch.long)
    Xv = torch.tensor(Xva, device=dev)
    best, best_state, bad = -1.0, None, 0
    n = len(Xt)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model, Xt[idx], yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = eval_fn(model, Xv) if eval_fn else model(Xv)
            pred = pv.argmax(1).cpu().numpy()
        score = f1_score(yva, pred, average="macro")
        if score > best + 1e-5:
            best, bad = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= patience or (time.time() - t0) / 60 > max_minutes:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, {"epochs": ep + 1, "val_macro_f1": float(best)}


def _torch_size(model):
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes


def _n_params(model):
    return int(sum(p.numel() for p in model.parameters()))


class _MLPNet(nn.Module if torch else object):
    def __init__(self, d, K, hidden=(256, 256), drop=0.1):
        super().__init__()
        layers, prev = [], d
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(drop)]
            prev = h
        layers.append(nn.Linear(prev, K))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MLP(Base):
    name = "MLP"

    def __init__(self, hidden=(256, 256), drop=0.1, epochs=100):
        self.hidden, self.drop, self.epochs = hidden, drop, epochs

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        self.prep = _Prep().fit(Xtr, seed)
        Xt, Xv = self.prep(Xtr), self.prep(Xva)
        self.K = n_classes
        self.net = _MLPNet(Xt.shape[1], n_classes, self.hidden, self.drop)
        w = torch.tensor(_class_weights(ytr, n_classes), dtype=torch.float32, device=_device())
        lf = lambda m, x, y: F.cross_entropy(m(x), y, weight=w)
        self.net, self.info = _train_torch(self.net, lf, Xt, ytr, Xv, yva, n_classes, seed, epochs=self.epochs)
        return self

    def predict_proba(self, X):
        dev = next(self.net.parameters()).device
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                x = torch.tensor(self.prep(X[i:i + 65536]), device=dev)
                out.append(F.softmax(self.net(x), 1).cpu().numpy())
        return np.concatenate(out)

    def cpu_predict_fn(self):
        net = _clone_cpu(self.net)
        prep = self.prep

        def f(X):
            with torch.no_grad():
                return net(torch.from_numpy(prep(X))).argmax(1).numpy()
        return f

    def complexity(self):
        return {"params": _n_params(self.net), "macs_per_flow": _mlp_macs(self.net)}

    def size_bytes(self):
        return _torch_size(self.net) + _pickle_size(self.prep.qt)


def _clone_cpu(net):
    import copy
    c = copy.deepcopy(net).to("cpu")
    c.eval()
    return c


def _mlp_macs(net):
    return int(sum(m.in_features * m.out_features for m in net.modules() if isinstance(m, nn.Linear)))


# ============================================================================ TabM (ICLR 2025)
class TabM(Base):
    """TabM with piecewise-linear embeddings via the official `tabm` + `rtdl_num_embeddings` packages."""
    name = "TabM"

    def __init__(self, k=32, n_blocks=3, d_block=512, epochs=100, bs=1024, lr=2e-3, wd=3e-4, n_bins=48,
                 use_ple=True):
        self.cfg = dict(k=k, n_blocks=n_blocks, d_block=d_block, epochs=epochs, bs=bs, lr=lr, wd=wd,
                        n_bins=n_bins, use_ple=use_ple)

    def _make(self, d, K, Xt_tensor=None, y=None):
        import tabm
        import rtdl_num_embeddings as rne
        emb = None
        if self.cfg["use_ple"]:
            if Xt_tensor is not None:
                try:
                    self.bins = rne.compute_bins(Xt_tensor, n_bins=self.cfg["n_bins"])
                except TypeError:
                    self.bins = rne.compute_bins(Xt_tensor)
            emb = rne.PiecewiseLinearEmbeddings(self.bins, d_embedding=16, activation=False, version="B")
        return tabm.TabM.make(n_num_features=d, cat_cardinalities=[], d_out=K, num_embeddings=emb,
                              k=self.cfg["k"], n_blocks=self.cfg["n_blocks"], d_block=self.cfg["d_block"])

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        self.prep = _Prep().fit(Xtr, seed)
        Xt, Xv = self.prep(Xtr), self.prep(Xva)
        # a feature that is non-constant in the raw training data can still be constant after the quantile
        # transform (all of its rare values fall outside the fitted quantile subsample); PLE bins reject such
        # columns and they carry no information to the network, so they are dropped (no-op otherwise)
        cols = np.flatnonzero(Xt.max(0) > Xt.min(0))
        if len(cols) < Xt.shape[1]:
            self.prep.keep = self.prep.keep[cols]
            self.prep.q = [self.prep.q[j] for j in cols]
            Xt, Xv = Xt[:, cols], Xv[:, cols]
        self.K, self.d = n_classes, Xt.shape[1]
        torch.manual_seed(seed)
        # bins from the whole training split: every kept feature is non-constant there (a random subsample can
        # make a rarely non-zero feature constant, which rtdl_num_embeddings.compute_bins rejects)
        sub = torch.tensor(Xt if len(Xt) <= 1_500_000 else
                           Xt[np.random.default_rng(seed).choice(len(Xt), 1_500_000, replace=False)])
        self.net = self._make(self.d, n_classes, sub)
        w = torch.tensor(_class_weights(ytr, n_classes), dtype=torch.float32, device=_device())
        k = self.cfg["k"]

        def lf(m, x, y):
            out = m(x)                                   # (B, k, K)
            return F.cross_entropy(out.flatten(0, 1), y.repeat_interleave(k), weight=w)

        def ev(m, x):
            outs = []
            for i in range(0, len(x), 16384):
                outs.append(F.softmax(m(x[i:i + 16384]), -1).mean(1))
            return torch.cat(outs)
        self.net, self.info = _train_torch(self.net, lf, Xt, ytr, Xv, yva, n_classes, seed,
                                           epochs=self.cfg["epochs"], bs=self.cfg["bs"], lr=self.cfg["lr"],
                                           wd=self.cfg["wd"], eval_fn=ev)
        return self

    def predict_proba(self, X):
        dev = next(self.net.parameters()).device
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 16384):
                x = torch.tensor(self.prep(X[i:i + 16384]), device=dev)
                out.append(F.softmax(self.net(x), -1).mean(1).cpu().numpy())
        return np.concatenate(out)

    def cpu_predict_fn(self):
        net = _clone_cpu(self.net)
        prep = self.prep

        def f(X):
            with torch.no_grad():
                return F.softmax(net(torch.from_numpy(prep(X))), -1).mean(1).argmax(1).numpy()
        return f

    def complexity(self):
        return {"params": _n_params(self.net), "k": self.cfg["k"]}

    def size_bytes(self):
        return _torch_size(self.net) + _pickle_size(self.prep.qt)


# ============================================================================ RealMLP (NeurIPS 2024)
class RealMLP(Base):
    name = "RealMLP"

    def __init__(self, n_epochs=256, **extra):
        self.n_epochs = n_epochs
        self.extra = extra

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        from pytabkit import RealMLP_TD_Classifier
        self.K = n_classes
        self.m = RealMLP_TD_Classifier(device=_device(), random_state=seed, n_cv=1, n_refit=0,
                                       n_epochs=self.n_epochs, verbosity=0, **self.extra)
        self.m.fit(Xtr, ytr, Xva, yva)
        self.fit_timing_data(Xtr, ytr)
        return self

    def predict_proba(self, X):
        return _expand(self.m.predict_proba(X), getattr(self.m, "classes_", np.arange(self.K)), self.K)

    def cpu_predict_fn(self):
        """Inference cost depends only on the architecture, so a CPU twin with the same
        configuration, trained for one epoch on a small subset, is timed on the CPU."""
        from pytabkit import RealMLP_TD_Classifier
        Xs, ys = self._timing_data
        twin = RealMLP_TD_Classifier(device="cpu", random_state=0, n_cv=1, n_refit=0, n_epochs=1, verbosity=0,
                                     **self.extra)
        twin.fit(Xs, ys)
        return twin.predict

    def fit_timing_data(self, X, y):
        idx = _stratified_cap(y, 5000, 0)
        self._timing_data = (X[idx], y[idx])

    def size_bytes(self):
        return _pickle_size(self.m)


# ============================================================================ TabPFN v2 (Nature 2025)
class TabPFNv2(Base):
    """TabPFN v2 with a stratified context subsample; many-class problems via the ECOC wrapper."""
    name = "TabPFN-v2"

    def __init__(self, context=10_000, n_estimators=4):
        self.context, self.n_estimators = context, n_estimators

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        from tabpfn import TabPFNClassifier
        kw = dict(device=_device(), n_estimators=self.n_estimators, ignore_pretraining_limits=True)
        base = None
        for extra in ({"fit_mode": "fit_with_cache"}, {}):
            try:
                from tabpfn.constants import ModelVersion
                base = TabPFNClassifier.create_default_for_version(ModelVersion.V2, **kw, **extra)
                break
            except Exception as exc:  # older package layouts / unsupported kwargs
                log("TabPFN create_default_for_version failed:", exc)
        if base is None:
            base = TabPFNClassifier(**kw)
        self.version_info = str(getattr(base, "model_path", "v2"))
        self.K = n_classes
        idx = _stratified_cap(ytr, self.context, seed)
        Xc, yc = Xtr[idx], ytr[idx]
        if len(np.unique(yc)) > 10:
            from tabpfn_extensions.many_class import ManyClassClassifier
            self.m = ManyClassClassifier(estimator=base, alphabet_size=10, random_state=seed)
        else:
            self.m = base
        self.m.fit(Xc, yc)
        return self

    def predict_proba(self, X):
        out = []
        for i in range(0, len(X), 2048):
            out.append(_expand(self.m.predict_proba(X[i:i + 2048]), getattr(self.m, "classes_", np.arange(self.K)), self.K))
        return np.concatenate(out)

    def predict_proba_all(self, X):
        """One call for the whole set: the many-class wrapper re-fits its per-code contexts on every
        predict call, so chunking multiplies the cost."""
        return _expand(self.m.predict_proba(X), getattr(self.m, "classes_", np.arange(self.K)), self.K)

    def size_bytes(self):
        return -1  # weights are a fixed pre-trained checkpoint; reported separately


def _stratified_cap(y, total, seed):
    """Stratified subsample of about `total` rows, keeping every class present."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    per = max(1, total // len(classes))
    idx = []
    for c, n in zip(classes, counts):
        ii = np.flatnonzero(y == c)
        idx.append(rng.choice(ii, min(n, per), replace=False))
    idx = np.concatenate(idx)
    if len(idx) < total:
        rest = np.setdiff1d(np.arange(len(y)), idx)
        idx = np.concatenate([idx, rng.choice(rest, min(len(rest), total - len(idx)), replace=False)])
    return np.sort(idx)


# ============================================================================ Early-exit DNN (SAC 2025 style)
class _EENet(nn.Module if torch else object):
    def __init__(self, d, K, w1=64, w2=(256, 256)):
        super().__init__()
        self.block1 = nn.Sequential(nn.Linear(d, w1), nn.ReLU())
        self.exit1 = nn.Linear(w1, K)
        layers, prev = [], w1
        for h in w2:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.1)]
            prev = h
        self.block2 = nn.Sequential(*layers)
        self.exit2 = nn.Linear(prev, K)

    def forward(self, x):
        h = self.block1(x)
        return self.exit1(h), self.exit2(self.block2(h))


class EarlyExitDNN(Base):
    """Two-exit network trained with a joint loss; the exit-1 confidence threshold is chosen by
    NSGA-II on validation data (objectives: normalised processing cost, 1 - macro-F1), operating
    point = knee of the Pareto front (closest to the utopia point), following Simioni et al. (SAC 2025),
    where the operator picks a Pareto point. No reject option: every flow receives a label."""
    name = "EarlyExit-DNN"

    def __init__(self, epochs=100):
        self.epochs = epochs

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        from sklearn.metrics import f1_score
        self.prep = _Prep().fit(Xtr, seed)
        Xt, Xv = self.prep(Xtr), self.prep(Xva)
        self.K = n_classes
        self.net = _EENet(Xt.shape[1], n_classes)
        w = torch.tensor(_class_weights(ytr, n_classes), dtype=torch.float32, device=_device())

        def lf(m, x, y):
            a, b = m(x)
            return F.cross_entropy(a, y, weight=w) + F.cross_entropy(b, y, weight=w)
        ev = lambda m, x: m(x)[1]
        self.net, self.info = _train_torch(self.net, lf, Xt, ytr, Xv, yva, n_classes, seed, epochs=self.epochs,
                                           eval_fn=ev)
        with torch.no_grad():
            a, b = self.net(torch.tensor(Xv, device=next(self.net.parameters()).device))
            pa, pb = F.softmax(a, 1).cpu().numpy(), F.softmax(b, 1).cpu().numpy()
        conf, la, lb = pa.max(1), pa.argmax(1), pb.argmax(1)
        c1, c2 = self._costs()

        def objectives(t):
            ex = conf >= t
            pred = np.where(ex, la, lb)
            cost = (c1 + (~ex).mean() * c2) / (c1 + c2)
            return cost, 1 - f1_score(yva, pred, average="macro")
        self.threshold, self.pareto = _nsga2_threshold(objectives, seed)
        return self

    def _costs(self):
        c1 = sum(m.in_features * m.out_features for m in list(self.net.block1) + [self.net.exit1] if isinstance(m, nn.Linear))
        c2 = sum(m.in_features * m.out_features for m in list(self.net.block2) + [self.net.exit2] if isinstance(m, nn.Linear))
        return c1, c2

    def predict_proba(self, X):
        dev = next(self.net.parameters()).device
        out = []
        with torch.no_grad():
            for i in range(0, len(X), 65536):
                x = torch.tensor(self.prep(X[i:i + 65536]), device=dev)
                a, b = self.net(x)
                pa, pb = F.softmax(a, 1), F.softmax(b, 1)
                ex = (pa.max(1).values >= self.threshold).unsqueeze(1)
                out.append(torch.where(ex, pa, pb).cpu().numpy())
        return np.concatenate(out)

    def exit_rate(self, X):
        dev = next(self.net.parameters()).device
        with torch.no_grad():
            a, _ = self.net(torch.tensor(self.prep(X[:200_000]), device=dev))
            return float((F.softmax(a, 1).max(1).values >= self.threshold).float().mean())

    def cpu_predict_fn(self):
        net = _clone_cpu(self.net)
        prep, thr = self.prep, self.threshold

        def f(X):
            with torch.no_grad():
                x = torch.from_numpy(prep(X))
                h = net.block1(x)
                pa = F.softmax(net.exit1(h), 1)
                conf, la = pa.max(1)
                out = la.clone()
                d = conf < thr
                if bool(d.any()):
                    out[d] = net.exit2(net.block2(h[d])).argmax(1)
                return out.numpy()
        return f

    def complexity(self):
        c1, c2 = self._costs()
        return {"params": _n_params(self.net), "macs_exit1": c1, "macs_full": c1 + c2,
                "threshold": float(self.threshold)}

    def size_bytes(self):
        return _torch_size(self.net) + _pickle_size(self.prep.qt)


def _nsga2_threshold(objectives, seed):
    """NSGA-II over a single threshold in [0, 1]; returns the knee point and the front."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.optimize import minimize

    class P(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=1, n_obj=2, xl=np.array([0.0]), xu=np.array([1.0]))

        def _evaluate(self, x, out, *a, **k):
            out["F"] = list(objectives(float(x[0])))
    res = minimize(P(), NSGA2(pop_size=40), ("n_gen", 30), seed=seed, verbose=False)
    Fr = np.atleast_2d(res.F)
    Xr = np.atleast_1d(res.X).reshape(-1)
    Fn = (Fr - Fr.min(0)) / np.maximum(Fr.max(0) - Fr.min(0), 1e-12)
    knee = int(np.argmin(np.linalg.norm(Fn, axis=1)))
    return float(Xr[knee]), [{"threshold": float(x), "cost": float(f[0]), "err": float(f[1])} for x, f in zip(Xr, Fr)]


# ============================================================================ Two-stage DT -> ensemble (CMC 2026 style)
class TwoStage(Base):
    """Kuo et al. (CMC 2026): mutual-information feature selection; stage 1 = decision tree that
    recognises the dominant DDoS family (each DDoS sub-type, or 'other'); stage 2 = soft-voting
    RF + XGBoost + AdaBoost over the remaining classes."""
    name = "TwoStage-DT-Ens"

    def __init__(self, family_classes, n_features=20, max_rows_mi=200_000):
        self.family = np.asarray(sorted(family_classes))
        self.n_features, self.max_rows_mi = n_features, max_rows_mi

    def fit(self, Xtr, ytr, Xva, yva, n_classes, seed=0):
        from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, VotingClassifier
        from sklearn.feature_selection import mutual_info_classif
        from sklearn.tree import DecisionTreeClassifier
        import xgboost as xgb
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(Xtr), min(len(Xtr), self.max_rows_mi), replace=False)
        mi = mutual_info_classif(Xtr[idx], ytr[idx], random_state=seed)
        self.cols = np.sort(np.argsort(-mi)[: min(self.n_features, Xtr.shape[1])])
        X1 = Xtr[:, self.cols]
        self.K = n_classes
        OTHER = n_classes                                  # extra label for "not DDoS family"
        in_fam = np.isin(ytr, self.family)
        y1 = np.where(in_fam, ytr, OTHER)
        self.s1 = DecisionTreeClassifier(class_weight=_cw(), random_state=seed).fit(X1, y1)
        rest = ~in_fam
        rest_classes = np.unique(ytr[rest])
        self.rest_map = rest_classes
        y2 = np.searchsorted(rest_classes, ytr[rest])
        xg = xgb.XGBClassifier(n_estimators=200, max_depth=8, learning_rate=0.1, tree_method="hist",
                               random_state=seed, n_jobs=-1)
        self.s2 = VotingClassifier([
            ("rf", RandomForestClassifier(n_estimators=100, class_weight=_cw("balanced_subsample"), n_jobs=-1, random_state=seed)),
            ("xgb", xg),
            ("ada", AdaBoostClassifier(n_estimators=100, random_state=seed)),
        ], voting="soft")
        sw2 = _sw(y2)
        if sw2 is None:
            self.s2.fit(X1[rest], y2)
        else:
            self.s2.fit(X1[rest], y2, sample_weight=sw2)
        for est in self.s2.estimators_:
            if hasattr(est, "set_params"):
                try:
                    est.set_params(n_jobs=1)
                except Exception:
                    pass
        return self

    def predict(self, X):
        X1 = X[:, self.cols]
        p1 = self.s1.predict(X1)
        out = p1.copy()
        other = p1 == self.K
        if other.any():
            out[other] = self.rest_map[self.s2.predict(X1[other])]
        return out

    def predict_proba(self, X):
        P = np.zeros((len(X), self.K))
        P[np.arange(len(X)), self.predict(X)] = 1.0
        return P

    def stage1_exit_rate(self, X):
        return float((self.s1.predict(X[:, self.cols]) != self.K).mean())

    def complexity(self):
        rf = self.s2.estimators_[0]
        return {"stage1_nodes": int(self.s1.tree_.node_count), "n_features": int(len(self.cols)),
                "rf_nodes": int(sum(e.tree_.node_count for e in rf.estimators_))}

    def size_bytes(self):
        return _pickle_size(self.s1) + _pickle_size(self.s2)
