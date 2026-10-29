"""Empirical validation of the finite-sample guarantee by repeated random re-partitioning.

The leaf order (fitted on cal-A), the screener and the expert are fixed. The pool cal-B ∪ test is
re-split R times into a calibration part of size n_cal and an evaluation part; each time the exit set
is certified on the calibration part and the realised risks are measured on the evaluation part.
Theory: for every risk, the fraction of repetitions with a realised risk above its budget should be
≲ delta (it can be slightly above because the evaluation part is finite).
"""
import math

import numpy as np

from certified import fixed_sequence, min_certifiable_eps, pvalues_vec


def _cum(p, mask, L):
    idx = p[mask & (p >= 0)]
    return np.bincount(idx, minlength=L).cumsum()


def certify_from_positions(p, leaf_pred, yhat_e, y, benign, L, delta, eps_miss, eps_cons, eps_recall,
                           adapt=True, classes=None, pvalue="binom"):
    """Fixed-sequence LTT on precomputed leaf positions. Returns j_hat and the budgets used."""
    n = len(p)
    risks = []
    miss = (leaf_pred == benign) & (yhat_e != benign)
    risks.append(("miss", _cum(p, miss, L) / max(n, 1), n, eps_miss))
    if eps_cons is not None:
        risks.append(("cons", _cum(p, leaf_pred != yhat_e, L) / max(n, 1), n, eps_cons))
    budgets = {"miss": eps_miss, "cons": eps_cons}
    if eps_recall is not None and y is not None:
        for k in (classes if classes is not None else np.unique(y)):
            mk = y == k
            nk = int(mk.sum())
            if nk == 0:
                continue
            e = eps_recall
            if adapt:
                e = max(e, 2.0 * min_certifiable_eps(nk, delta, pvalue))
            e = min(e, 1.0)
            loss = mk & (yhat_e == k) & (leaf_pred != k)
            risks.append((f"recall_{k}", _cum(p, loss, L) / nk, nk, e))
            budgets[f"recall_{k}"] = e
    if L == 0:
        return 0, budgets
    pmax = np.max(np.vstack([pvalues_vec(r * nn, int(nn), float(e), pvalue) for _, r, nn, e in risks]), axis=0)
    return fixed_sequence(pmax, delta), budgets


def realised(p, leaf_pred, yhat_e, y, benign, j_hat, budgets):
    exits = (p >= 0) & (p < j_hat)
    out = {"exit_rate": float(exits.mean()),
           "miss": float(np.mean(exits & (leaf_pred == benign) & (yhat_e != benign))),
           "cons": float(np.mean(exits & (leaf_pred != yhat_e)))}
    worst_excess = -1.0
    for name, b in budgets.items():
        if not name.startswith("recall_"):
            continue
        k = int(name.split("_")[1])
        mk = y == k
        if mk.sum() == 0:
            continue
        loss = float(np.mean((yhat_e[mk] == k) & exits[mk] & (leaf_pred[mk] != k)))
        worst_excess = max(worst_excess, loss - b)
    out["recall_worst_excess"] = worst_excess
    return out


def resplit_validation(p, leaf_pred, yhat_e, y, benign, L, n_cal, R, delta, eps_miss, eps_cons, eps_recall,
                       seed=0, stratified=True, pvalue="binom"):
    rng = np.random.default_rng(seed)
    N = len(p)
    rows = []
    for r in range(R):
        if stratified:
            cal = []
            frac = n_cal / N
            for k in np.unique(y):
                idx = np.flatnonzero(y == k)
                m = max(1, int(round(frac * len(idx))))
                cal.append(rng.choice(idx, min(m, len(idx)), replace=False))
            cal = np.concatenate(cal)
        else:
            cal = rng.choice(N, n_cal, replace=False)
        ev = np.ones(N, dtype=bool)
        ev[cal] = False
        j, bud = certify_from_positions(p[cal], leaf_pred[cal], yhat_e[cal], y[cal], benign, L, delta,
                                        eps_miss, eps_cons, eps_recall, pvalue=pvalue)
        res = realised(p[ev], leaf_pred[ev], yhat_e[ev], y[ev], benign, j, bud)
        res["j_hat"] = j
        res["viol_miss"] = res["miss"] > eps_miss
        res["viol_cons"] = eps_cons is not None and res["cons"] > eps_cons
        res["viol_recall"] = res["recall_worst_excess"] > 0
        rows.append(res)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ("exit_rate", "miss", "cons", "viol_miss",
                                                              "viol_cons", "viol_recall")}
    agg["viol_any"] = float(np.mean([r["viol_miss"] or r["viol_cons"] or r["viol_recall"] for r in rows]))
    agg["exit_rate_sd"] = float(np.std([r["exit_rate"] for r in rows]))
    agg["R"] = R
    agg["n_cal"] = int(n_cal)
    return agg, rows


def certify_plugin(p, leaf_pred, yhat_e, y, benign, L, eps_miss, eps_cons, eps_recall, classes=None):
    """Uncertified baseline: the largest prefix whose EMPIRICAL risks are all within budget
    (what a practitioner would do by tuning on a validation set). No finite-sample correction."""
    n = len(p)
    curves = [(_cum(p, (leaf_pred == benign) & (yhat_e != benign), L) / max(n, 1), eps_miss)]
    if eps_cons is not None:
        curves.append((_cum(p, leaf_pred != yhat_e, L) / max(n, 1), eps_cons))
    budgets = {"miss": eps_miss, "cons": eps_cons}
    if eps_recall is not None and y is not None:
        for k in (classes if classes is not None else np.unique(y)):
            mk = y == k
            nk = int(mk.sum())
            if nk == 0:
                continue
            curves.append((_cum(p, mk & (yhat_e == k) & (leaf_pred != k), L) / nk, eps_recall))
            budgets[f"recall_{k}"] = eps_recall
    ok = np.ones(L, dtype=bool)
    for r, e in curves:
        ok &= r <= e
    bad = np.flatnonzero(~ok)
    j_hat = int(bad[0]) if len(bad) else L
    return j_hat, budgets


def positions(router, X):
    """Step at which each sample's leaf enters the exit order (-1 if never) and the leaf predictions."""
    leaf = router.tree.apply(X)
    pos = np.full(len(router.leaf_class_), -1, dtype=np.int64)
    pos[router.order_] = np.arange(len(router.order_))
    return pos[leaf], router.leaf_class_[leaf]


def resplit_validation_multi(p_list, leaf_pred, yhat_e, y, benign, L_list, n_cal, R, delta, eps_miss, eps_cons,
                             eps_recall, seed=0, pvalue="binom"):
    """Re-split validation of multi-start testing: each start is certified at delta/len(p_list); the
    certified policy with the largest calibration exit fraction is evaluated."""
    rng = np.random.default_rng(seed)
    N = len(leaf_pred)
    m = len(p_list)
    rows = []
    for _ in range(R):
        cal = []
        frac = n_cal / N
        for k in np.unique(y):
            idx = np.flatnonzero(y == k)
            cal.append(rng.choice(idx, min(max(1, int(round(frac * len(idx)))), len(idx)), replace=False))
        cal = np.concatenate(cal)
        ev = np.ones(N, dtype=bool)
        ev[cal] = False
        best = None
        for p, L in zip(p_list, L_list):
            j, bud = certify_from_positions(p[cal], leaf_pred[cal], yhat_e[cal], y[cal], benign, L, delta / m,
                                            eps_miss, eps_cons, eps_recall, pvalue=pvalue)
            f = float(((p[cal] >= 0) & (p[cal] < j)).mean())
            if best is None or f > best[0]:
                best = (f, p, j, bud)
        _, p, j, bud = best
        res = realised(p[ev], leaf_pred[ev], yhat_e[ev], y[ev], benign, j, bud)
        res["viol_miss"] = res["miss"] > eps_miss
        res["viol_cons"] = eps_cons is not None and res["cons"] > eps_cons
        res["viol_recall"] = res["recall_worst_excess"] > 0
        rows.append(res)
    agg = {k: float(np.mean([r[k] for r in rows])) for k in ("exit_rate", "miss", "cons", "viol_miss",
                                                              "viol_cons", "viol_recall")}
    agg["viol_any"] = float(np.mean([r["viol_miss"] or r["viol_cons"] or r["viol_recall"] for r in rows]))
    agg["exit_rate_sd"] = float(np.std([r["exit_rate"] for r in rows]))
    agg["R"], agg["n_cal"] = R, int(n_cal)
    return agg, rows


def realised_router(router, leaf, yhat_e, y, benign):
    """Realised risks of a fitted router's exit set on (leaf ids, expert predictions, labels), with every
    per-class recall loss compared to the budget the kept policy was certified at."""
    ex = router.exit_mask_[leaf]
    lp = router.leaf_class_[leaf]
    out = {"exit_rate": float(ex.mean()),
           "miss": float(np.mean(ex & (lp == benign) & (yhat_e != benign))),
           "cons": float(np.mean(ex & (lp != yhat_e)))}
    worst, worst_loss = -1.0, 0.0
    for k, b in (router.class_eps_ or {}).items():
        mk = y == k
        if mk.sum() == 0:
            continue
        loss = float(np.mean((yhat_e[mk] == k) & ex[mk] & (lp[mk] != k)))
        worst = max(worst, loss - b)
        worst_loss = max(worst_loss, loss)
    out["recall_worst_excess"] = worst
    out["recall_worst_loss"] = worst_loss
    return out


def resplit_validation_router(make_router, la, ea, ya, lpool, epool, ypool, benign, n_cal, R, seed=0,
                              starts=None, label_free=False):
    """Re-split validation of the full certification procedure (multi-start, both kinds of starts).

    The pool (calibration split B and test) is re-partitioned R times uniformly at random into a
    calibration part of size n_cal and an evaluation part; the complete procedure is re-run on the
    calibration part (new random half for the B1 starts each time) and the kept policy's realised risks
    are measured on the evaluation part. Theory: the fraction of repetitions in which any realised risk
    exceeds its budget should be <= delta (up to the finite size of the evaluation part)."""
    from certified import DEFAULT_STARTS
    starts = starts or DEFAULT_STARTS
    rng = np.random.default_rng(seed)
    N = len(lpool)
    rows = []
    for r in range(R):
        perm = rng.permutation(N)
        cal, ev = perm[:n_cal], perm[n_cal:]
        router = make_router()
        router.fit_multistart_leaves(la, ea, None if label_free else ya, lpool[cal], epool[cal],
                                     None if label_free else ypool[cal], starts=starts, split_seed=seed * 1000 + r)
        res = realised_router(router, lpool[ev], epool[ev], ypool[ev], benign)
        res["chosen"] = router.chosen_mode_
        res["viol_miss"] = res["miss"] > router.eps_miss
        res["viol_cons"] = router.eps_cons is not None and res["cons"] > router.eps_cons
        res["viol_recall"] = res["recall_worst_excess"] > 0
        rows.append(res)
    agg = {k: float(np.mean([r_[k] for r_ in rows])) for k in ("exit_rate", "miss", "cons", "viol_miss",
                                                               "viol_cons", "viol_recall")}
    agg["viol_any"] = float(np.mean([r_["viol_miss"] or r_["viol_cons"] or r_["viol_recall"] for r_ in rows]))
    agg["exit_rate_sd"] = float(np.std([r_["exit_rate"] for r_ in rows]))
    agg["chosen_counts"] = {c: int(sum(r_["chosen"] == c for r_ in rows)) for c in sorted({r_["chosen"] for r_ in rows})}
    agg["R"], agg["n_cal"] = R, int(n_cal)
    return agg, rows


def plugin_router(router, la, ea, ya, lb, eb, yb, mode="feasible_budget"):
    """Uncertified baseline on the same screener: order the leaves on split A (same order family as the
    certified procedure), then keep the longest prefix whose EMPIRICAL risks on split B are all within the
    nominal budgets (what a practitioner tuning on a validation set would do; no finite-sample correction).
    Sets router.exit_mask_ and router.class_eps_ (nominal budgets) and returns the prefix length."""
    st = router.stats_from_leaves(la, ea, ya)
    router.class_eps_ = {k: router.eps_recall for k in np.unique(yb)} if (yb is not None and router.eps_recall) else {}
    router.order_from_stats(st, mode, n_test=len(lb), delta_test=router.delta)
    order = router.order_
    L = len(order)
    pos = np.full(len(router.leaf_class_), -1, dtype=np.int64)
    pos[order] = np.arange(L)
    p = pos[lb]
    lp = router.leaf_class_[lb]
    n = len(lb)
    ok = np.ones(L, dtype=bool)
    ok &= _cum(p, (lp == router.benign) & (eb != router.benign), L) / n <= router.eps_miss
    if router.eps_cons is not None:
        ok &= _cum(p, lp != eb, L) / n <= router.eps_cons
    for k, b in router.class_eps_.items():
        mk = yb == k
        nk = int(mk.sum())
        if nk:
            ok &= _cum(p, mk & (eb == k) & (lp != k), L) / nk <= b
    bad = np.flatnonzero(~ok)
    j = int(bad[0]) if len(bad) else L
    mask = np.zeros(len(router.leaf_class_), dtype=bool)
    mask[order[:j]] = True
    router.exit_mask_ = mask
    return j


def resplit_validation_plugin(make_router, la, ea, ya, lpool, epool, ypool, benign, n_cal, R, seed=0):
    """Same re-splits as resplit_validation_router, for the uncertified plug-in rule (nominal budgets)."""
    rng = np.random.default_rng(seed)
    N = len(lpool)
    rows = []
    for r in range(R):
        perm = rng.permutation(N)
        cal, ev = perm[:n_cal], perm[n_cal:]
        router = make_router()
        plugin_router(router, la, ea, ya, lpool[cal], epool[cal], ypool[cal])
        res = realised_router(router, lpool[ev], epool[ev], ypool[ev], benign)
        res["viol_miss"] = res["miss"] > router.eps_miss
        res["viol_cons"] = router.eps_cons is not None and res["cons"] > router.eps_cons
        res["viol_recall"] = res["recall_worst_excess"] > 0
        rows.append(res)
    agg = {k: float(np.mean([r_[k] for r_ in rows])) for k in ("exit_rate", "miss", "cons", "viol_miss",
                                                               "viol_cons", "viol_recall")}
    agg["viol_any"] = float(np.mean([r_["viol_miss"] or r_["viol_cons"] or r_["viol_recall"] for r_ in rows]))
    agg["exit_rate_sd"] = float(np.std([r_["exit_rate"] for r_ in rows]))
    agg["R"], agg["n_cal"] = R, int(n_cal)
    return agg, rows
