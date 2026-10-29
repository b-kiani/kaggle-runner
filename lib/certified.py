"""Certified exit routing for a two-stage intrusion detector.

Stage 1 (screener): a decision tree. Each leaf predicts one class.
Stage 2 (expert): any strong classifier.
Router: a leaf either *exits* (its prediction is final) or *defers* the flow to the expert.

Which leaves exit is decided with Learn-then-Test (Angelopoulos et al.). A candidate order of the leaves
is fixed on data independent of the testing split; the nested policies "exit the first j leaves" are then
tested in that order (fixed-sequence testing) with exact binomial p-values on the testing split. Several
risks are controlled at once (max p-value). Several orders ("starts") are tested, each at level
delta / (number of starts) (Bonferroni), and the certified policy with the largest calibration exit
fraction is kept: with probability at least 1 - delta, every certified policy - in particular the kept
one - has every controlled risk within its budget.

Starts. An order can be learned on calibration split A and tested on the whole calibration split B
("A" starts), or learned on a random half B1 of split B and tested on the other half B2 ("B1" starts).
The second kind keeps working when split A is not exchangeable with deployment traffic (e.g. a temporal
protocol in which split A comes from an earlier period); both kinds are valid because every order is
independent of the data it is tested on.

Orders. A base order ranks leaves by budget consumption per unit of traffic ("budget") or by a lower
confidence bound on agreement with the expert ("agreement"). The *feasible* variants then walk the base
order and move to the back every leaf whose losses, added to those of the leaves already accepted, would
push any risk past the binomial critical count of the testing split (counts on the ordering data are
rescaled to the testing split's size). Without this step a single lossy leaf early in the order stops the
fixed-sequence test and blocks every later leaf.

Risks (losses are in {0,1}; all are monotone in j):
  miss      P(exit with 'benign' while the expert flags an attack)                    label-free
  cons      P(exit with a class different from the expert's)                           label-free
  recall_k  P(expert right on class k, cascade wrong | y = k), every class k           needs labels
Per-class budgets: eps_k = max(eps_recall, 2 * eps_min(n_k)), with eps_min(n) = 1 - (delta/m)^(1/n) the
smallest budget certifiable with zero observed losses and n_k the class count of the start's testing split
(the kept policy reports the budgets it was certified at).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom


# --------------------------------------------------------------------------- p-values
def _h1(a, b):
    a = min(max(a, 1e-12), 1 - 1e-12)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def hb_pvalue(risk_hat: float, n: int, alpha: float) -> float:
    """Hoeffding-Bentkus p-value for H0: R > alpha, given empirical risk on n i.i.d. losses in [0,1]."""
    if n <= 0:
        return 1.0
    if risk_hat >= alpha:
        return 1.0
    hoeff = math.exp(-n * _h1(min(risk_hat, alpha), alpha))
    bentkus = math.e * binom.cdf(math.ceil(n * risk_hat), n, alpha)
    return float(min(hoeff, bentkus, 1.0))


def binom_pvalue(risk_hat: float, n: int, alpha: float) -> float:
    """Exact one-sided binomial p-value for H0: R >= alpha when the n losses are i.i.d. Bernoulli(R).

    Valid because P(Bin(n, R) <= k) <= P(Bin(n, alpha) <= k) for every R >= alpha. All losses used
    here are 0/1 indicators, so this test applies and is uniformly tighter than Hoeffding-Bentkus."""
    if n <= 0:
        return 1.0
    k = int(round(risk_hat * n))
    return float(binom.cdf(k, n, alpha))


PVALUE = {"binom": binom_pvalue, "hb": hb_pvalue}


def pvalues_vec(counts, n: int, alpha: float, kind: str = "binom") -> np.ndarray:
    """Vectorised p-values for H0: R >= alpha along a path of cumulative loss counts (same tests as above)."""
    counts = np.asarray(counts, dtype=np.float64)
    if n <= 0:
        return np.ones_like(counts)
    if kind == "binom":
        return binom.cdf(np.rint(counts), n, alpha)
    if alpha >= 1.0:
        return np.zeros_like(counts)
    r = counts / n
    a = np.clip(r, 1e-12, 1 - 1e-12)
    h1 = a * np.log(a / alpha) + (1 - a) * np.log((1 - a) / (1 - alpha))
    hoeff = np.exp(-n * np.where(r < alpha, h1, 0.0))
    bentkus = math.e * binom.cdf(np.ceil(counts - 1e-9), n, alpha)
    p = np.minimum(np.minimum(hoeff, bentkus), 1.0)
    return np.where(r >= alpha, 1.0, p)


def fixed_sequence(pmax: np.ndarray, delta: float) -> int:
    """Fixed-sequence testing along a pre-specified order: accept steps until the first p-value > delta."""
    bad = np.flatnonzero(pmax > delta)
    return int(bad[0]) if len(bad) else int(len(pmax))


def min_certifiable_eps(n: int, delta: float, pvalue: str = "binom") -> float:
    """Smallest budget that can be certified with zero observed loss on n samples."""
    if n <= 0:
        return 1.0
    if pvalue == "hb":
        return float(1.0 - (delta / math.e) ** (1.0 / n))
    return float(1.0 - delta ** (1.0 / n))


def crit_count(n: int, eps: float, delta: float, pvalue: str = "binom") -> int:
    """Largest loss count on n samples that still rejects H0: R >= eps at level delta (-1: none)."""
    if n <= 0 or eps >= 1.0:
        return n if eps >= 1.0 else -1
    hi = int(n * eps) + 2
    cs = np.arange(0, hi + 1)
    p = pvalues_vec(cs, n, eps, pvalue)
    ok = np.flatnonzero(p <= delta)
    return int(ok[-1]) if len(ok) else -1


# --------------------------------------------------------------------------- leaf statistics
def wilson_lower(k, n, z=1.6449):
    """One-sided Wilson lower bound for a binomial proportion (vectorised)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    out = np.zeros_like(k)
    m = n > 0
    p = k[m] / n[m]
    denom = 1 + z * z / n[m]
    centre = p + z * z / (2 * n[m])
    rad = z * np.sqrt(p * (1 - p) / n[m] + z * z / (4 * n[m] ** 2))
    out[m] = (centre - rad) / denom
    return out


def random_half(n: int, seed: int) -> np.ndarray:
    """Boolean mask of a uniformly random subset of size floor(n/2) (B1); the rest (B2) is then an i.i.d.
    sample of the calibration distribution given its size, independent of B1."""
    h1 = np.zeros(n, dtype=bool)
    h1[np.random.default_rng(seed).permutation(n)[: n // 2]] = True
    return h1


@dataclass
class LeafStats:
    """Per-leaf loss counts of one data split (node-indexed arrays)."""
    N: int
    n: np.ndarray
    miss: np.ndarray
    cons: np.ndarray
    rec: dict            # class -> per-leaf count of (y = k, expert = k, leaf class != k)
    present: dict        # class -> per-leaf count of (y = k)
    nk: dict             # class -> count in the split


@dataclass
class CertificationResult:
    exit_leaves: np.ndarray            # leaf ids that exit
    order: np.ndarray                  # all candidate leaves in testing order
    j_hat: int                         # number of leaves accepted along the order
    budgets: dict
    delta: float
    path: list = field(default_factory=list)   # per-step diagnostics (risk estimates, p-values)
    stop: str | None = None                    # risk that stopped the fixed-sequence test


DEFAULT_STARTS = (("A", "feasible_budget"), ("A", "attack_first"), ("A", "feasible_agreement"),
                  ("B1", "feasible_budget"), ("B1", "feasible_agreement"))
LEGACY_STARTS = (("A", "budget"), ("A", "clean_first"), ("A", "attack_first"))


class CertifiedRouter:
    """Orders candidate exit leaves and certifies the exit set (Learn-then-Test)."""

    def __init__(self, tree, benign_index: int, delta: float = 0.05, eps_miss: float = 0.001,
                 eps_cons: float | None = 0.01, eps_recall: float | None = 0.01,
                 min_leaf_cal_a: int = 1, recall_classes: list[int] | None = None,
                 adapt_eps_to_n: bool = True, secure: bool = False, pvalue: str = "binom",
                 include_benign_recall: bool = True):
        self.tree = tree
        self.include_benign_recall = include_benign_recall
        self.secure = secure
        self.pvalue = pvalue
        self.benign = benign_index
        self.delta = delta
        self.eps_miss = eps_miss
        self.eps_cons = eps_cons
        self.eps_recall = eps_recall
        self.min_leaf_cal_a = min_leaf_cal_a
        self.recall_classes = recall_classes
        self.adapt = adapt_eps_to_n
        self.class_eps_ = None             # per-class budgets fixed for all starts (set by fit_multistart)
        leaves, leaf_class = self._leaf_info()
        self.leaves_ = leaves
        self.leaf_class_ = leaf_class
        self.exit_mask_ = None

    # leaves: the tree's internal node ids of leaves; prediction of each leaf = argmax value
    def _leaf_info(self):
        t = self.tree.tree_
        leaves = np.flatnonzero(t.children_left == -1)
        leaf_class = np.full(t.node_count, -1, dtype=np.int64)
        leaf_class[leaves] = self.tree.classes_[np.argmax(t.value[leaves, 0, :], axis=1)]
        return leaves, leaf_class

    # ------------------------------------------------------------------ statistics and budgets
    def stats_from_leaves(self, leaf, yhat, y=None) -> LeafStats:
        nn = len(self.leaf_class_)
        lp = self.leaf_class_[leaf]
        n = np.bincount(leaf, minlength=nn).astype(float)
        miss = np.bincount(leaf, weights=((lp == self.benign) & (yhat != self.benign)).astype(float), minlength=nn)
        cons = np.bincount(leaf, weights=(lp != yhat).astype(float), minlength=nn)
        rec, present, nk = {}, {}, {}
        if y is not None and self.eps_recall is not None:
            for k in self._recall_classes(y):
                mk = y == k
                nk[k] = int(mk.sum())
                rec[k] = np.bincount(leaf, weights=(mk & (yhat == k) & (lp != k)).astype(float), minlength=nn)
                present[k] = np.bincount(leaf, weights=mk.astype(float), minlength=nn)
        return LeafStats(len(leaf), n, miss, cons, rec, present, nk)

    def _recall_classes(self, y):
        if self.recall_classes is not None:
            return [int(k) for k in self.recall_classes]
        # every class, benign included: benign "recall" = 1 - false-positive rate, so the cascade may
        # not raise false alarms by more than its budget either
        return [int(k) for k in np.unique(y) if self.include_benign_recall or k != self.benign]

    def class_budgets(self, y, delta):
        """eps_k = max(eps_recall, 2 * eps_min(n_k)) from the class counts of the calibration split."""
        if y is None or self.eps_recall is None:
            return {}
        out = {}
        for k in self._recall_classes(y):
            nk = int((y == k).sum())
            e = self.eps_recall
            if self.adapt:
                e = max(e, 2.0 * min_certifiable_eps(nk, delta, self.pvalue))
            out[k] = float(min(e, 1.0))
        return out

    # ------------------------------------------------------------------ orders
    def _candidates(self, st: LeafStats):
        cand = self.leaves_[st.n[self.leaves_] >= self.min_leaf_cal_a]
        if self.secure:
            # secure policy: the cheap stage may raise alerts but never clears traffic as benign,
            # so evading the screener cannot bypass the expert
            cand = cand[self.leaf_class_[cand] != self.benign]
        return cand

    def _base_order(self, st: LeafStats, cand, mode, eps_k):
        lc = self.leaf_class_
        n = st.n
        if mode == "agreement":
            lcb = wilson_lower(n - st.cons, n)
            return cand[np.lexsort((-n[cand], -lcb[cand]))]
        N = max(st.N, 1)
        is_benign_leaf = lc == self.benign
        cost = np.where(is_benign_leaf, (st.miss + 0.5) / (N * self.eps_miss), 0.0)
        if self.eps_cons is not None:
            cost = cost + (st.cons + 0.5) / (N * self.eps_cons)
        for k, rk in st.rec.items():
            ek = eps_k.get(k, self.eps_recall)
            cost = cost + np.where(st.present[k] > 0, (rk + 0.5) / (max(st.nk[k], 1) * ek), 0.0)
        ratio = cost / np.maximum(n, 1.0)
        self.leaf_cost_ = cost
        if mode == "attack_first":
            # attack-predicting leaves first (budget order), benign leaves last
            return cand[np.lexsort((-n[cand], ratio[cand], is_benign_leaf[cand].astype(np.int8)))]
        if mode == "clean_first":
            lossy = (is_benign_leaf & (st.miss > 0)) | (st.cons > 0)
            for k, rk in st.rec.items():
                lossy |= rk > 0
            return cand[np.lexsort((-n[cand], ratio[cand], lossy[cand]))]
        return cand[np.lexsort((-n[cand], ratio[cand]))]          # "budget"

    def _feasible(self, st: LeafStats, base, n_test: int, nk_test: dict, delta_test: float, eps_k: dict,
                  safety: float = 1.0):
        """Move to the back every leaf that would push a cumulative risk past the testing split's critical
        count (ordering-split counts rescaled to the testing split's size)."""
        scale = n_test / max(st.N, 1)
        names, caps = ["miss", "cons"], [crit_count(n_test, self.eps_miss, delta_test, self.pvalue),
                                          crit_count(n_test, self.eps_cons, delta_test, self.pvalue)
                                          if self.eps_cons is not None else np.inf]
        rows = [np.where(self.leaf_class_ == self.benign, st.miss, 0.0) * scale,
                st.cons * scale if self.eps_cons is not None else np.zeros_like(st.cons)]
        for k, rk in st.rec.items():
            nkt = nk_test.get(k, int(round(st.nk[k] * scale)))
            names.append(k)
            caps.append(crit_count(nkt, eps_k.get(k, self.eps_recall), delta_test, self.pvalue))
            rows.append(rk * (nkt / max(st.nk[k], 1)))
        R = np.vstack(rows)                       # risks x nodes, expected counts on the testing split
        caps = np.asarray(caps, dtype=float) * safety
        sub = R[:, base]
        nz = [np.flatnonzero(sub[:, i] > 0) for i in range(sub.shape[1])]
        used = np.zeros(len(caps))
        front = np.zeros(len(base), dtype=bool)
        for i in range(len(base)):
            idx = nz[i]
            if len(idx) == 0:
                front[i] = True
                continue
            v = sub[idx, i]
            if np.all(used[idx] + v <= caps[idx] + 1e-9):
                used[idx] += v
                front[i] = True
        return np.concatenate([base[front], base[~front]]), int(front.sum())

    def order_from_stats(self, st: LeafStats, mode: str, n_test: int | None = None, nk_test: dict | None = None,
                         delta_test: float | None = None, eps_k: dict | None = None):
        eps_k = eps_k if eps_k is not None else (self.class_eps_ or {})
        cand = self._candidates(st)
        feasible = mode.startswith("feasible_")
        base = self._base_order(st, cand, mode.replace("feasible_", ""), eps_k)
        self.front_len_ = None
        if feasible:
            base, self.front_len_ = self._feasible(st, base, n_test if n_test else st.N, nk_test or {},
                                                   delta_test if delta_test else self.delta, eps_k)
        self.order_ = base
        return base

    def order_leaves(self, X_a, yhat_expert_a, y_a=None, mode="budget", n_test=None, nk_test=None, delta_test=None):
        """Order candidate exit leaves on an ordering split (default: calibration split A)."""
        st = self.stats_from_leaves(self.tree.apply(X_a), yhat_expert_a, y_a)
        self.leaf_lcb_ = wilson_lower(st.n - st.cons, st.n)
        self.leaf_mass_a_ = st.n
        return self.order_from_stats(st, mode, n_test, nk_test, delta_test)

    # ------------------------------------------------------------------ testing
    def _risks_along_path(self, X_b, yhat_expert_b, y_b=None, leaf_b=None):
        """Cumulative per-step losses when leaves are added in self.order_."""
        lb = self.tree.apply(X_b) if leaf_b is None else leaf_b
        pos = np.full(len(self.leaf_class_), -1, dtype=np.int64)
        pos[self.order_] = np.arange(len(self.order_))
        p = pos[lb]                                  # step at which each sample starts exiting (-1: never)
        leaf_pred = self.leaf_class_[lb]
        n = len(lb)
        L = len(self.order_)
        risks = {}

        def cum(loss_mask, denom):
            # number of losses incurred once the first j leaves exit, for j = 1..L
            idx = p[loss_mask & (p >= 0)]
            c = np.bincount(idx, minlength=L).cumsum()
            return c / max(denom, 1), denom

        miss = (leaf_pred == self.benign) & (yhat_expert_b != self.benign)
        risks["miss"] = (*cum(miss, n), self.eps_miss)
        if self.eps_cons is not None:
            risks["cons"] = (*cum(leaf_pred != yhat_expert_b, n), self.eps_cons)
        if self.eps_recall is not None and y_b is not None:
            for k in self._recall_classes(y_b):
                mk = y_b == k
                nk = int(mk.sum())
                if nk == 0:
                    continue
                loss = mk & (yhat_expert_b == k) & (leaf_pred != k)
                if self.class_eps_ is not None and k in self.class_eps_:
                    eps_k = self.class_eps_[k]
                else:
                    eps_k = self.eps_recall
                    if self.adapt:
                        eps_k = max(eps_k, 2.0 * min_certifiable_eps(nk, self.delta, self.pvalue))
                risks[f"recall_{k}"] = (*cum(loss, nk), min(eps_k, 1.0))
        exit_frac = np.bincount(p[p >= 0], minlength=L).cumsum() / n
        return risks, exit_frac

    def certify(self, X_b, yhat_expert_b, y_b=None, leaf_b=None) -> CertificationResult:
        risks, exit_frac = self._risks_along_path(X_b, yhat_expert_b, y_b, leaf_b)
        L = len(self.order_)
        names = list(risks)
        if L and names:
            P = np.vstack([pvalues_vec(r * n, int(n), float(eps), self.pvalue) for r, n, eps in risks.values()])
            pmax = P.max(0)
        else:
            P, pmax = np.zeros((0, L)), np.zeros(L)
        # fixed-sequence testing stops at the first step whose null cannot be rejected
        j_hat = fixed_sequence(pmax, self.delta)
        stop = names[int(np.argmax(P[:, j_hat]))] if (names and j_hat < L) else None
        path = []
        for j in sorted(set(list(range(min(L, 50))) + list(range(0, L, max(1, L // 100))) + ([j_hat - 1, j_hat] if L else []))):
            if 0 <= j < L:
                w = int(np.argmax(P[:, j])) if len(names) else 0
                path.append({"j": j + 1, "exit_frac": float(exit_frac[j]), "p_max": float(pmax[j]),
                             "worst": names[w] if names else None,
                             "risks": {k: float(v[0][j]) for k, v in risks.items() if k in ("miss", "cons")}})
        exit_leaves = self.order_[:j_hat]
        mask = np.zeros(len(self.leaf_class_), dtype=bool)
        mask[exit_leaves] = True
        self.exit_mask_ = mask
        budgets = {k: float(v[2]) for k, v in risks.items()}
        return CertificationResult(exit_leaves, self.order_, j_hat, budgets, self.delta, path, stop)

    def fit_multistart(self, X_a, yhat_a, y_a, X_b, yhat_b, y_b=None, starts=DEFAULT_STARTS, split_seed=0,
                       modes=None):
        """Multi-start fixed-sequence testing (Learn-then-Test, Bonferroni over starts). Every start is an
        order fixed on data independent of its testing data: ("A", mode) orders on split A and tests on the
        whole split B; ("B1", mode) orders on a uniformly random half B1 of split B and tests on the other
        half B2. Each start is tested at level delta / (number of starts); the certified policy with the
        largest exit fraction on split B is kept. All tested policies are simultaneously valid with
        probability >= 1 - delta, so choosing among the certified ones keeps the guarantee."""
        if modes is not None:                     # backwards compatible: modes on split A only
            starts = tuple(("A", m) for m in modes)
        la = self.tree.apply(X_a) if X_a is not None else None
        lb = self.tree.apply(X_b)
        return self.fit_multistart_leaves(la, yhat_a, y_a, lb, yhat_b, y_b, starts, split_seed)

    def fit_multistart_leaves(self, la, yhat_a, y_a, lb, yhat_b, y_b=None, starts=DEFAULT_STARTS, split_seed=0):
        """fit_multistart on precomputed leaf ids (la: ordering split A, lb: calibration split B)."""
        base_delta = self.delta
        m = len(starts)
        d_test = base_delta / m
        st_a = self.stats_from_leaves(la, yhat_a, y_a) if la is not None else None
        h1 = None
        if any(src == "B1" for src, _ in starts):
            h1 = random_half(len(lb), split_seed)
            st_b1 = self.stats_from_leaves(lb[h1], yhat_b[h1], None if y_b is None else y_b[h1])
        best = None
        info = {}
        self.delta = d_test
        try:
            for src, mode in starts:
                # per-class budgets from the class counts of the start's testing split
                if src == "A":
                    self.class_eps_ = self.class_budgets(y_b, d_test)
                    self.order_from_stats(st_a, mode, n_test=len(lb), delta_test=d_test)
                    res = self.certify(None, yhat_b, y_b, leaf_b=lb)
                else:
                    y_b2 = None if y_b is None else y_b[~h1]
                    self.class_eps_ = self.class_budgets(y_b2, d_test)
                    self.order_from_stats(st_b1, mode, n_test=int((~h1).sum()), delta_test=d_test)
                    res = self.certify(None, yhat_b[~h1], y_b2, leaf_b=lb[~h1])
                frac = float(self.exit_mask_[lb].mean())
                key = f"{src}:{mode}"
                info[key] = {"j_hat": int(res.j_hat), "exit_frac_cal_b": frac, "stop": res.stop,
                             "front": self.front_len_, "candidates": int(len(res.order))}
                if best is None or frac > best[0]:
                    best = (frac, key, self.order_.copy(), self.exit_mask_.copy(), res, dict(self.class_eps_ or {}))
        finally:
            self.delta = base_delta
        frac, key, order, mask, res, ceps = best
        self.order_, self.exit_mask_, self.class_eps_ = order, mask, ceps
        self.chosen_mode_, self.multistart_info_ = key, info
        self.result_ = res
        self.split_b1_ = h1
        return res

    # ------------------------------------------------------------------ inference
    def route(self, X):
        leaf = self.tree.apply(X)
        return self.exit_mask_[leaf], self.leaf_class_[leaf]

    def predict(self, X, expert_predict):
        exits, pred = self.route(X)
        out = pred.copy()
        d = ~exits
        if d.any():
            out[d] = expert_predict(X[d])
        return out, exits
