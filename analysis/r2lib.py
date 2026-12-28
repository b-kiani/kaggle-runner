"""Certification on leaf-level exports (no tree, no features). Shared by the revision-2 analyses."""
import sys

import numpy as np

sys.path.insert(0, "lib")
from certified import DEFAULT_STARTS, CertifiedRouter, random_half  # noqa: E402

ROOT = ".results/results"
DS = {"ciciot2023": "CICIoT2023", "ciciomt2024": "CICIoMT2024", "ciciiot2025": "CIC IIoT 2025"}
B = dict(delta=0.05, eps_miss=0.001, eps_cons=0.01, eps_recall=0.01)


class LeafRouter(CertifiedRouter):
    def __init__(self, leaves, leaf_class, labels=True, secure=False, budgets=B, **kw):
        self._l, self._c = leaves.astype(np.int64), leaf_class.astype(np.int64)
        super().__init__(None, benign_index=0, delta=budgets["delta"], eps_miss=budgets["eps_miss"], eps_cons=budgets["eps_cons"],
                         eps_recall=budgets["eps_recall"] if labels else None, secure=secure, **kw)

    def _leaf_info(self):
        return self._l, self._c


def load(ds, seed, root=ROOT, exp=None, sub=None):
    z = np.load(f"{root}/{exp or 'r3x-' + ds}/run/kaggle_output/{sub or ds}/seed{seed}/leaves.npz")
    d = {k: z[k] for k in z.files}
    for k in d:
        if k.startswith(("leaf_", "ref_", "y_", "spec")) and d[k].ndim == 1:
            d[k] = d[k].astype(np.int64)
    return d


def certify_starts(mk, order_sets, tests, starts, delta):
    """Multi-start LTT with arbitrary (order data, test data) pairs.
    order_sets / tests: name -> (leaf, ref, y); starts: list of (order name, mode, test name). Each start at delta/m;
    the certified policy with the largest share on tests['_select'] is kept. Order data must be independent of test data."""
    m = len(starts)
    best = None
    stats = {}
    for on, mode, tn in starts:
        r = mk()
        r.delta = delta / m
        lo, eo, yo = order_sets[on]
        lt, et, yt = tests[tn]
        if on not in stats:
            stats[on] = r.stats_from_leaves(lo, eo, yo)
        r.class_eps_ = r.class_budgets(yt, r.delta)
        r.order_from_stats(stats[on], mode, n_test=len(lt), nk_test=None if yt is None else
                           {k: int(c) for k, c in enumerate(np.bincount(yt)) if c}, delta_test=r.delta)
        r.certify(None, et, yt, leaf_b=lt)
        share = float(r.exit_mask_[tests["_select"][0]].mean())
        r.start_ = f"{on}:{mode}>{tn}"
        if best is None or share > best[0]:
            best = (share, r)
    return best[1]


def realised(mask, lc, l, e, y, eps, benign=0, w=None):
    ex = mask[l]
    lp = lc[l]
    w = np.ones(len(l)) if w is None else w
    W = w.sum()
    out = {"share": float((ex * w).sum() / W), "miss": float((w * (ex & (lp == benign) & (e != benign))).sum() / W),
           "cons": float((w * (ex & (lp != e))).sum() / W)}
    bad = ex & (e == y) & (lp != y)
    K = max(int(y.max()) + 1, 1)
    nk = np.bincount(y, weights=w, minlength=K)
    lk = np.bincount(y, weights=w * bad, minlength=K) / np.maximum(nk, 1e-12)
    out["loss_k"] = lk
    out["excess"] = max([lk[k] - v for k, v in (eps or {}).items() if k < K and nk[k] > 0], default=-1.0)
    return out


def macro_f1(y, p, w=None):
    K = int(max(y.max(), p.max())) + 1
    w = np.ones(len(y)) if w is None else w
    tp = np.bincount(y, weights=w * (y == p), minlength=K)
    s, q = np.bincount(y, weights=w, minlength=K), np.bincount(p, weights=w, minlength=K)
    f = np.where(s + q > 0, 2 * tp / np.maximum(s + q, 1e-12), 0)
    return float(f[s > 0].mean())


def published(d, labels=True, budgets=B, seed=0, idx=None, pool=None, **kw):
    """the published five-start procedure on (cal A, cal B)"""
    r = LeafRouter(d["leaves"], d["leaf_class"], labels=labels, budgets=budgets, **kw)
    lb, eb, yb = pool if pool is not None else (d["leaf_cal_b"], d["ref_cal_b"], d["y_cal_b"])
    r.fit_multistart_leaves(d["leaf_cal_a"], d["ref_cal_a"], d["y_cal_a"] if labels else None, lb, eb, yb if labels else None,
                            starts=DEFAULT_STARTS, split_seed=seed)
    return r


def crossfit(d, seed, K=5, with_A=True, modes=("feasible_budget",), delta=B["delta"], first_only=False, pool=None, budgets=B,
             extra_A_starts=()):
    """K-fold cross-fitting inside split B: for every fold the order is learned on that fold (plus split A, which may come
    from an earlier period: ordering needs no exchangeability) and tested on the other K-1 folds. Bonferroni over starts."""
    lb, eb, yb = pool if pool is not None else (d["leaf_cal_b"], d["ref_cal_b"], d["y_cal_b"])
    f = np.random.default_rng([seed, 17]).permutation(len(lb)) % K
    A = (d["leaf_cal_a"], d["ref_cal_a"], d["y_cal_a"])
    orders, tests, starts = {"A": A}, {"_select": (lb, eb, yb), "B": (lb, eb, yb)}, []
    for k in range(1 if first_only else K):
        i = f == k
        o = (lb[i], eb[i], yb[i])
        orders[f"o{k}"] = tuple(np.concatenate(t) for t in zip(A, o)) if with_A else o
        tests[f"t{k}"] = (lb[~i], eb[~i], yb[~i])
        starts += [(f"o{k}", m, f"t{k}") for m in modes]
    starts += [("A", m, "B") for m in extra_A_starts]
    return certify_starts(lambda: LeafRouter(d["leaves"], d["leaf_class"], budgets=budgets), orders, tests, starts, delta)


# ------------------------------------------------------------------ revision 2: conditional miss risk in the certificate
EPS_COND = 0.002       # share of expert-flagged flows the fast path may clear


class CertaRouter(LeafRouter):
    """CERTA as reported in revision 2: the published procedure with R_miss|A <= 0.2% tested alongside the other risks.
    Orders and levels are unchanged (the maximum over risks simply runs over one more risk)."""

    def _risks_along_path(self, X, e, y=None, leaf_b=None):
        risks, ef = super()._risks_along_path(X, e, y, leaf_b)
        rate, n, _ = risks["miss"]
        nf = int((e != self.benign).sum())
        risks["miss_cond"] = (rate * n / max(nf, 1), nf, EPS_COND)
        return risks, ef


def certa2(d, seed, pool=None, secure=False):
    r = CertaRouter(d["leaves"], d["leaf_class"], secure=secure)
    lb, eb, yb = pool if pool is not None else (d["leaf_cal_b"], d["ref_cal_b"], d["y_cal_b"])
    r.fit_multistart_leaves(d["leaf_cal_a"], d["ref_cal_a"], d["y_cal_a"], lb, eb, yb, split_seed=seed)
    return r


def curves(r, order, l, e, y, eps):
    """cumulative loss counts along an order: [(name, counts, n, budget)]"""
    L = len(order)
    pos = np.full(len(r.leaf_class_), -1, dtype=np.int64)
    pos[order] = np.arange(L)
    p, lp = pos[l], r.leaf_class_[l]
    cum = lambda m: np.bincount(p[m & (p >= 0)], minlength=L).cumsum()  # noqa: E731
    out = [("miss", cum((lp == 0) & (e != 0)), len(l), r.eps_miss), ("cons", cum(lp != e), len(l), r.eps_cons)]
    # class-conditional losses in one pass
    bad = (e == y) & (lp != y) & (p >= 0)
    for k, v in eps.items():
        out.append((f"recall_{k}", np.bincount(p[bad & (y == k)], minlength=L).cumsum(), int((y == k).sum()), v))
    return out


def prefix_mask(r, order, j):
    m = np.zeros(len(r.leaf_class_), dtype=bool)
    m[order[:j]] = True
    r.exit_mask_ = m
    return r


def plugin(d, pool, nominal=False, margin=None):
    """empirical risks (+ margin) within budget, order learned on split A (feasible_budget)"""
    lb, eb, yb = pool
    r = LeafRouter(d["leaves"], d["leaf_class"])
    st = r.stats_from_leaves(d["leaf_cal_a"], d["ref_cal_a"], d["y_cal_a"])
    eps = {int(k): 0.01 for k in np.unique(yb)} if nominal else r.class_budgets(yb, r.delta / 5)
    r.class_eps_ = eps
    r.order_from_stats(st, "feasible_budget", n_test=len(lb), delta_test=r.delta)
    ok = np.ones(len(r.order_), dtype=bool)
    for _, c, n, b in curves(r, r.order_, lb, eb, yb, eps):
        ok &= c / max(n, 1) + (margin(n) if margin else 0.0) <= b
    bad = np.flatnonzero(~ok)
    return prefix_mask(r, r.order_, int(bad[0]) if len(bad) else len(ok))


def union_prefix(d, pool, own=True):
    from certified import pvalues_vec
    lb, eb, yb = pool
    r = LeafRouter(d["leaves"], d["leaf_class"])
    st = r.stats_from_leaves(d["leaf_cal_a"], d["ref_cal_a"], d["y_cal_a"])
    eps = r.class_budgets(yb, r.delta / len(d["leaves"])) if own else r.class_budgets(yb, r.delta / 5)
    r.class_eps_ = eps
    r.order_from_stats(st, "budget")
    L = len(r.order_)
    P = np.zeros(L)
    for _, c, n, b in curves(r, r.order_, lb, eb, yb, eps):
        P = np.maximum(P, pvalues_vec(c, n, b))
    rej = np.flatnonzero(P <= r.delta / max(L, 1))
    return prefix_mask(r, r.order_, int(rej[-1] + 1) if len(rej) else 0)


def per_leaf(d, pool):
    from scipy.stats import beta
    lb, eb, yb = pool
    r = LeafRouter(d["leaves"], d["leaf_class"])
    eps = r.class_budgets(yb, r.delta / 5)
    r.class_eps_ = eps
    nn = len(r.leaf_class_)
    lp = r.leaf_class_[lb]
    n = np.bincount(lb, minlength=nn).astype(float)
    a = r.delta / (len(r.leaves_) * (2 + len(eps)))
    up = lambda x, m: np.where(m > 0, beta.ppf(1 - a, x + 1, np.maximum(m - x, 1e-12)), 1.0)  # noqa: E731
    ok = (up(np.bincount(lb, weights=(lp != eb) * 1.0, minlength=nn), n) <= r.eps_cons) & \
         (up(np.bincount(lb, weights=((lp == 0) & (eb != 0)) * 1.0, minlength=nn), n) <= r.eps_miss)
    for k, v in eps.items():
        mk = yb == k
        nk = np.bincount(lb[mk], minlength=nn).astype(float)
        lk = np.bincount(lb[mk], weights=((eb[mk] == k) & (lp[mk] != k)) * 1.0, minlength=nn)
        ok &= (nk == 0) | (up(lk, nk) <= v)
    m = np.zeros(nn, dtype=bool)
    m[r.leaves_[ok[r.leaves_] & (n[r.leaves_] > 0)]] = True
    r.exit_mask_ = m
    return r
