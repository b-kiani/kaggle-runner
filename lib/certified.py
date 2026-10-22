"""Certified exit routing for a two-stage intrusion detector.

Stage 1 (screener): a shallow decision tree. Each leaf predicts one class.
Stage 2 (expert): any strong classifier.
Router: a leaf either *exits* (its prediction is final) or *defers* the flow to the expert.

Which leaves exit is decided with Learn-then-Test (Angelopoulos et al.): leaves are ordered once on
calibration split A by a lower confidence bound on their agreement with the expert; the nested
policies "exit the first j leaves" are then tested in that fixed order on calibration split B with
Hoeffding-Bentkus p-values. Several risks are controlled at once (max p-value). With probability at
least 1 - delta over split B, every controlled risk of the selected policy is below its budget.

Risks (losses are in {0,1}; all are monotone in j):
  miss      P(exit with 'benign' while the expert flags an attack)                    label-free
  cons      P(exit with a class different from the expert's)                           label-free
  recall_k  P(expert right on class k, cascade wrong | y = k)  for each attack class k  needs labels
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import beta as beta_dist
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


@dataclass
class CertificationResult:
    exit_leaves: np.ndarray            # leaf ids that exit
    order: np.ndarray                  # all candidate leaves in testing order
    j_hat: int                         # number of leaves accepted along the order
    budgets: dict
    delta: float
    path: list = field(default_factory=list)   # per-step diagnostics (risk estimates, p-values)


class CertifiedRouter:
    """Fits leaf ordering on cal-A and certifies the exit set on cal-B."""

    def __init__(self, tree, benign_index: int, delta: float = 0.05, eps_miss: float = 0.001,
                 eps_cons: float | None = 0.01, eps_recall: float | None = 0.01,
                 min_leaf_cal_a: int = 5, recall_classes: list[int] | None = None,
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
        self.leaf_class_ = None
        self.exit_mask_ = None

    # leaves: the tree's internal node ids of leaves; prediction of each leaf = argmax value
    def _leaf_info(self):
        t = self.tree.tree_
        leaves = np.flatnonzero(t.children_left == -1)
        leaf_class = np.full(t.node_count, -1, dtype=np.int64)
        leaf_class[leaves] = self.tree.classes_[np.argmax(t.value[leaves, 0, :], axis=1)]
        return leaves, leaf_class

    def order_leaves(self, X_a, yhat_expert_a, y_a=None, mode="budget"):
        """Order candidate exit leaves on calibration split A.

        mode="agreement": by a Wilson lower bound on leaf agreement with the expert.
        mode="budget"   : greedy budget-per-traffic order. For each leaf, the loss it would add to every
                          controlled risk is estimated on split A (with a +0.5 pseudo-count) and divided
                          by that risk's budget; leaves are sorted by this budget consumption per unit of
                          traffic they would remove from the expert.
        """
        leaves, leaf_class = self._leaf_info()
        self.leaf_class_ = leaf_class
        la = self.tree.apply(X_a)
        n_nodes = len(leaf_class)
        n = np.bincount(la, minlength=n_nodes).astype(float)
        agree = np.bincount(la, weights=(leaf_class[la] == yhat_expert_a).astype(float), minlength=n_nodes)
        lcb = wilson_lower(agree, n)
        cand = leaves[n[leaves] >= self.min_leaf_cal_a]
        if self.secure:
            # secure policy: the cheap stage may raise alerts but never clears traffic as benign,
            # so evading the screener cannot bypass the expert
            cand = cand[leaf_class[cand] != self.benign]
        self.leaf_lcb_ = lcb
        self.leaf_mass_a_ = n
        if mode == "agreement":
            order = cand[np.lexsort((-n[cand], -lcb[cand]))]
        else:
            N = len(la)
            lp = leaf_class[la]
            cons = np.zeros(n_nodes)
            cost = np.zeros(n_nodes)
            miss = (lp == self.benign) & (yhat_expert_a != self.benign)
            c_miss = np.bincount(la, weights=miss.astype(float), minlength=n_nodes)
            is_benign_leaf = leaf_class == self.benign
            cost += np.where(is_benign_leaf, (c_miss + 0.5) / (N * self.eps_miss), 0.0)
            if self.eps_cons is not None:
                cons = np.bincount(la, weights=(lp != yhat_expert_a).astype(float), minlength=n_nodes)
                cost += (cons + 0.5) / (N * self.eps_cons)
            if self.eps_recall is not None and y_a is not None:
                for k in np.unique(y_a):
                    if k == self.benign and not self.include_benign_recall:
                        continue
                    mk = y_a == k
                    nk = mk.sum()
                    loss = mk & (yhat_expert_a == k) & (lp != k)
                    c = np.bincount(la, weights=loss.astype(float), minlength=n_nodes)
                    present = np.bincount(la, weights=mk.astype(float), minlength=n_nodes) > 0
                    cost += np.where(present, (c + 0.5) / (max(nk, 1) * self.eps_recall), 0.0)
            ratio = cost / np.maximum(n, 1.0)
            if mode == "attack_first":
                # attack-predicting leaves first (budget order), benign leaves last: the prefix is the
                # secure policy, so the full policy can only extend it
                benign_leaf = is_benign_leaf.astype(np.int8)
                order = cand[np.lexsort((-n[cand], ratio[cand], benign_leaf[cand]))]
            elif mode == "clean_first":
                # leaves with no observed loss on split A for any controlled risk go first (largest first),
                # then the rest by budget consumption per unit of traffic
                lossy = np.zeros(n_nodes, dtype=bool)
                lossy |= is_benign_leaf & (c_miss > 0)
                if self.eps_cons is not None:
                    lossy |= cons > 0
                if self.eps_recall is not None and y_a is not None:
                    lossy |= self._recall_loss_any(la, lp, y_a, yhat_expert_a, n_nodes)
                order = cand[np.lexsort((-n[cand], ratio[cand], lossy[cand]))]
            else:
                order = cand[np.lexsort((-n[cand], ratio[cand]))]
            self.leaf_cost_ = cost
        self.order_ = order
        return order

    def _recall_loss_any(self, la, lp, y_a, yhat_a, n_nodes):
        loss = (yhat_a == y_a) & (lp != y_a)
        if not self.include_benign_recall:
            loss &= y_a != self.benign
        return np.bincount(la, weights=loss.astype(float), minlength=n_nodes) > 0

    def _risks_along_path(self, X_b, yhat_expert_b, y_b=None):
        """Cumulative per-step losses when leaves are added in self.order_."""
        lb = self.tree.apply(X_b)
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
            classes = self.recall_classes
            if classes is None:
                # every class, benign included: benign "recall" = 1 - false-positive rate, so the cascade
                # may not raise false alarms by more than its budget either
                classes = [int(k) for k in np.unique(y_b) if self.include_benign_recall or k != self.benign]
            for k in classes:
                mk = y_b == k
                nk = int(mk.sum())
                if nk == 0:
                    continue
                loss = mk & (yhat_expert_b == k) & (leaf_pred != k)
                eps_k = self.eps_recall
                if self.adapt:
                    eps_k = max(eps_k, 2.0 * min_certifiable_eps(nk, self.delta, self.pvalue))
                risks[f"recall_{k}"] = (*cum(loss, nk), min(eps_k, 1.0))
        exit_frac = np.bincount(p[p >= 0], minlength=L).cumsum() / n
        return risks, exit_frac

    def certify(self, X_b, yhat_expert_b, y_b=None) -> CertificationResult:
        risks, exit_frac = self._risks_along_path(X_b, yhat_expert_b, y_b)
        L = len(self.order_)
        names = list(risks)
        if L and names:
            P = np.vstack([pvalues_vec(r * n, int(n), float(eps), self.pvalue) for r, n, eps in risks.values()])
            pmax = P.max(0)
        else:
            P, pmax = np.zeros((0, L)), np.zeros(L)
        # fixed-sequence testing stops at the first step whose null cannot be rejected
        j_hat = fixed_sequence(pmax, self.delta)
        path = []
        for j in sorted(set(list(range(min(L, 200))) + list(range(0, L, 10)) + ([j_hat - 1, j_hat] if L else []))):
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
        return CertificationResult(exit_leaves, self.order_, j_hat, budgets, self.delta, path)

    def fit_multistart(self, X_a, yhat_a, y_a, X_b, yhat_b, y_b=None,
                       modes=("budget", "clean_first", "attack_first")):
        """Multi-start fixed-sequence testing (Learn-then-Test, Bonferroni over starts): every leaf order
        is fixed on split A and tested on split B at level delta/len(modes); the certified policy with the
        largest exit fraction on split B is kept. All tested policies are simultaneously valid with
        probability >= 1 - delta, so choosing among the certified ones keeps the guarantee."""
        base_delta = self.delta
        m = len(modes)
        best = None
        info = {}
        for mode in modes:
            self.order_leaves(X_a, yhat_a, y_a, mode=mode)
            self.delta = base_delta / m
            try:
                res = self.certify(X_b, yhat_b, y_b)
            finally:
                self.delta = base_delta
            lb = self.tree.apply(X_b)
            frac = float(self.exit_mask_[lb].mean())
            info[mode] = {"j_hat": int(res.j_hat), "exit_frac_cal_b": frac}
            if best is None or frac > best[0]:
                best = (frac, mode, self.order_.copy(), self.exit_mask_.copy(), res)
        frac, mode, order, mask, res = best
        self.order_, self.exit_mask_ = order, mask
        self.chosen_mode_, self.multistart_info_ = mode, info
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
