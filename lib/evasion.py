"""White-box evasion of the screener (feature space) to compare the efficient and the secure exit policy.

Threat model: the attacker knows the screener (tree and exit set) and can shift the features of an attack
flow by at most tau standard deviations per feature (L-infinity, standardised units). Every leaf of the
tree is an axis-aligned box, so the cheapest way to make the fast path output 'benign' is to project the
flow onto the nearest box of a benign exit leaf.

  efficient policy  : success if some benign EXIT leaf is within tau (the fast path then clears the flow).
  secure policy     : benign leaves never exit, so the projected flow reaches the expert; success only if
                      the expert also labels the projection benign (the attacker tries the K nearest
                      benign leaves and keeps any projection the expert clears).
  expert alone      : the same projections sent to the expert (transfer of the screener-guided attack).
Feature-space perturbations ignore whether a modified window is realisable as traffic, so the numbers are
an upper bound on what such an attacker can achieve; they compare policies, not absolute robustness.
"""
import numpy as np


def leaf_boxes(tree):
    t = tree.tree_
    n, d = t.node_count, t.n_features
    lo = np.full((n, d), -np.inf)
    hi = np.full((n, d), np.inf)
    stack = [0]
    while stack:
        i = stack.pop()
        l, r = t.children_left[i], t.children_right[i]
        if l == -1:
            continue
        f, thr = t.feature[i], t.threshold[i]
        lo[l], hi[l] = lo[i], hi[i].copy()
        hi[l, f] = min(hi[l, f], thr)
        lo[r], hi[r] = lo[i].copy(), hi[i]
        lo[r, f] = max(lo[r, f], thr)
        stack += [l, r]
    return lo, hi


def _project(X, lo, hi):
    """Closest point of the box (lo, hi] to every row of X (strict lower bound nudged up)."""
    lo_ = np.where(np.isfinite(lo), np.nextafter(lo.astype(np.float32), np.float32(np.inf)), -np.inf)
    return np.clip(X, lo_, hi).astype(np.float32)


def evasion_curve(tree, exit_mask, leaf_class, benign, expert_predict, X_att, scale, taus, k_nearest=10,
                  chunk=96, expert_predict_efficient=None):
    """expert_predict: slow path of the secure policy; expert_predict_efficient: slow path of the efficient
    policy (defaults to the same function)."""
    expert_eff = expert_predict_efficient or expert_predict
    lo, hi = leaf_boxes(tree)
    leaves = np.flatnonzero(tree.tree_.children_left == -1)
    ben_leaves = leaves[leaf_class[leaves] == benign]
    ben_exit = ben_leaves[exit_mask[ben_leaves]]
    s = np.maximum(scale, 1e-9)
    n = len(X_att)
    d_exit = np.full(n, np.inf)
    best_secure = np.full(n, np.inf)          # smallest tau at which some projection is cleared by the expert
    best_eff = np.full(n, np.inf)             # same with the efficient policy's slow path
    for a in range(0, n, chunk):
        X = X_att[a:a + chunk].astype(np.float64)
        if len(ben_exit):
            # distance (L-inf, standardised) to every benign exit box
            gap = np.maximum(lo[ben_exit][None] - X[:, None], 0) + np.maximum(X[:, None] - hi[ben_exit][None], 0)
            d_exit[a:a + chunk] = (gap / s).max(2).min(1)
        if len(ben_leaves):
            gap = np.maximum(lo[ben_leaves][None] - X[:, None], 0) + np.maximum(X[:, None] - hi[ben_leaves][None], 0)
            dist = (gap / s).max(2)                                   # (chunk, n_benign_leaves)
            kk = min(k_nearest, dist.shape[1])
            near = np.argpartition(dist, kk - 1, axis=1)[:, :kk]
            rows = np.repeat(np.arange(len(X)), kk)
            cand = ben_leaves[near.ravel()]
            P = _project(np.repeat(X, kk, axis=0), lo[cand], hi[cand])
            cleared = expert_predict(P) == benign
            dd = dist[rows, near.ravel()]
            best_secure[a:a + chunk] = np.where(cleared, dd, np.inf).reshape(len(X), kk).min(1)
            cleared_e = cleared if expert_eff is expert_predict else (expert_eff(P) == benign)
            best_eff[a:a + chunk] = np.where(cleared_e, dd, np.inf).reshape(len(X), kk).min(1)
    out = {"n_attack_flows": int(n), "benign_exit_leaves": int(len(ben_exit)), "benign_leaves": int(len(ben_leaves)),
           "taus": [float(t) for t in taus], "efficient": [], "secure": []}
    # efficient policy: a benign exit leaf clears the flow on the fast path, and a deferred benign leaf
    # clears it if the expert agrees; secure policy: only the latter
    d_eff = np.minimum(d_exit, best_eff)
    for t in taus:
        out["efficient"].append(float(np.mean(d_eff <= t)))
        out["secure"].append(float(np.mean(best_secure <= t)))
    med = lambda v: float(np.median(v)) if np.isfinite(np.median(v)) else None  # noqa: E731
    out["median_tau_efficient"] = med(d_eff)
    out["median_tau_secure"] = med(best_secure)
    return out
