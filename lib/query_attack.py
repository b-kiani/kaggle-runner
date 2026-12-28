"""Score-guided query attack, vectorised over flows (revision 2, Table 16).

Same search as the per-flow version used in revision 1: from the current best point, `pop` uniform proposals per
step inside the L-inf ball of radius tau (standard deviations), clipped to the ball and to the realisability
constraints; a flow is evaded as soon as one proposal is labelled benign; otherwise the proposal with the highest
benign score becomes the new best point. At most steps * pop queries per flow. Every model is attacked with the same
flows, the same budget and the same random stream.
"""
import numpy as np


def query_attack(predict_score, X, benign, scale, tau, seed, ctrl=None, inc=None, steps=20, pop=50, chunk=400):
    """predict_score(Z) -> (labels, benign score). Returns (evaded, queries used per flow)."""
    n, d = X.shape
    movable = np.ones(d, dtype=bool) if ctrl is None else np.asarray(ctrl, dtype=bool)
    evaded = np.zeros(n, dtype=bool)
    used = np.zeros(n, dtype=np.int32)
    rad = (tau * scale)[None]
    for a in range(0, n, chunk):
        rng = np.random.default_rng([seed, a])
        x0 = X[a:a + chunk].astype(np.float64)
        lo, hi = x0 - rad, x0 + rad
        if inc is not None:
            lo = np.where(inc[None], x0, lo)
        lo, hi = np.where(movable[None], lo, x0), np.where(movable[None], hi, x0)
        pr, sc = predict_score(x0.astype(np.float32))
        best, bs = x0.copy(), np.asarray(sc, dtype=np.float64).copy()
        done = np.asarray(pr) == benign
        for _ in range(steps):
            act = np.flatnonzero(~done)
            if len(act) == 0:
                break
            m = len(act)
            S = rng.uniform(-1, 1, size=(m, pop, d)) * rad[None] * rng.uniform(0.1, 1.0, size=(m, pop, 1))
            C = np.clip(best[act][:, None] + S, lo[act][:, None], hi[act][:, None]).astype(np.float32)
            p, s = predict_score(C.reshape(m * pop, d))
            p, s = np.asarray(p).reshape(m, pop), np.asarray(s, dtype=np.float64).reshape(m, pop)
            used[a + act] += pop
            hit = (p == benign).any(1)
            done[act[hit]] = True
            j = s.argmax(1)
            sj = s[np.arange(m), j]
            up = (~hit) & (sj > bs[act])
            best[act[up]] = C[np.flatnonzero(up), j[up]].astype(np.float64)
            bs[act[up]] = sj[up]
        evaded[a:a + chunk] = done
    return evaded, used


def softmax_col(margin, col):
    m = margin - margin.max(1, keepdims=True)
    e = np.exp(m)
    return e[:, col] / e.sum(1)


def certa_predict_score(router, tree, spec, benign):
    """Label and native benign score of the deployed cascade: P(benign) of the specialist for deferred flows, the
    benign fraction of the screener leaf for flows that exit."""
    t = tree.tree_
    v = t.value[:, 0, :]
    bcol = int(np.flatnonzero(tree.classes_ == benign)[0])
    leaf_benign = v[:, bcol] / np.maximum(v.sum(1), 1e-12)
    kcol = np.flatnonzero(spec.keep_ == benign)

    def f(Z):
        leaf = tree.apply(Z)
        ex = router.exit_mask_[leaf]
        lab = router.leaf_class_[leaf].copy()
        sc = leaf_benign[leaf].copy()
        dd = ~ex
        if dd.any():
            import os
            spec.b.set_param({"device": "cpu", "nthread": os.cpu_count() or 1})
            mg = spec._margin(spec.b, Z[dd])
            lab[dd] = spec.keep_[np.argmax(mg, axis=1)]
            sc[dd] = softmax_col(mg, int(kcol[0])) if len(kcol) else 0.0
        return lab, sc
    return f


def guided(predict_score, guide):
    """labels of one model, benign score of another (surrogate-guided attack)"""
    def f(Z):
        return predict_score(Z)[0], guide(Z)[1]
    return f
