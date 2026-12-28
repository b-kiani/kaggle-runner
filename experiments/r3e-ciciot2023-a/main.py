"""Stage R (CPU kernel): additional analyses requested in the IoT-4746968 revision, on the SAME models,
splits and certified routers as the published runs (stages O and G are attached as kernel inputs).

Per seed (enabled by rstage_config.json "tasks"):
  perclass   per-class budgets, realised loss, recall (expert / CERTA with expert slow path / deployed) with counts
  certproc   Table 11: corrected certification procedures on the same tree, same re-splits as Table 5
             (plug-in with nominal and with data-determined budgets, Hoeffding margin, union bound over prefixes,
              per-leaf Clopper-Pearson admission, marginal LTT after Jazbec et al. (one order, disagreement only),
              marginal multi-start LTT after Jang et al. (miss + disagreement)); every procedure is judged against
              the same data-determined per-class budgets as CERTA
  factor     Table 12: budget factor c in eps_k = max(eps_rec, c * eps_min(n_k)) (eps_min at delta/m, as in the code)
  baserate   Table 13: attack clearance and fast-path share at attack shares 10%, 1%, 0.1% (efficient, secure, and a
             conditional-miss certificate R_miss|A)
  evasion    Table 16: standalone decision tree, one-vs-all XGBoost and the reference expert vs CERTA, unconstrained
             and realisable perturbations
  bootstrap  Table A3: paired bootstrap of the macro-F1 difference CERTA - baseline (test flows)
  chrono     Table A5 (CIC IIoT 2025 only): certify on the first third of the later period, evaluate on the others
Outputs: /kaggle/working/<dataset>/seed<k>/r_<task>.json (+ r_bootstrap.npz)
"""
import glob
import json
import os
import pickle
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

from setup_env import ensure  # noqa: E402
PKG_VERSIONS = ensure(["threadpoolctl", "xgboost", "lightgbm", "catboost"])

import numpy as np  # noqa: E402
from scipy.stats import beta, binom  # noqa: E402

from certified import DEFAULT_STARTS, CertifiedRouter, min_certifiable_eps, pvalues_vec  # noqa: E402
from common import environment, log, out_dir, save_json, seed_everything  # noqa: E402
import data as D  # noqa: E402
from evasion import leaf_boxes, _project  # noqa: E402
from metrics import detection_report  # noqa: E402
import models as M  # noqa: E402
import ours as O  # noqa: E402
from registry import make_model  # noqa: E402
from validation import _cum, plugin_router, realised_router  # noqa: E402
from leaf_export import export_leaves  # noqa: E402
from query_attack import certa_predict_score, guided, query_attack  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "rstage_config.json")))
M.set_weighting(CFG.get("weighting", "none"))
DS = CFG["dataset"]
B = CFG["budgets"]
STARTS = tuple(tuple(x) for x in CFG.get("starts", DEFAULT_STARTS))
TASKS = set(CFG.get("tasks", []))

# attacker-controllable features (timing, size, rate, TTL); everything else (flags, counts, protocol indicators,
# derived statistics) is frozen. INCREASE_ONLY: sizes and durations can only grow (padding, delay).
CONTROLLABLE = {
    "ciciot2023": r"^(flow_duration|Header_Length|Duration|Rate|Srate|Drate|Tot sum|Min|Max|AVG|Std|Tot size)$",
    "ciciomt2024": r"^(Header_Length|Time_To_Live|Rate|Tot sum|Min|Max|AVG|Std|Tot size)$",
    "ciciiot2025": r"^network_(packet-size|payload-length|ip-length|header-length|time-delta|ttl|window-size)_|^network_interval-packets$",
}
INCREASE_ONLY = {
    "ciciot2023": r"^(flow_duration|Header_Length|Tot sum|Min|Max|AVG|Tot size)$",
    "ciciomt2024": r"^(Header_Length|Tot sum|Min|Max|AVG|Tot size)$",
    "ciciiot2025": r"^network_(packet-size|payload-length|ip-length|header-length|time-delta)_|^network_interval-packets$",
}


# ============================================================================ inputs
def find_one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    return hits[0] if hits else None


def load_pickle(p):
    with open(p, "rb") as f:
        return pickle.load(f)


def ours_artifacts(seed):
    p = find_one(f"/kaggle/input/**/{DS}/seed{seed}/ours/screener.pkl") or find_one(f"g_out/{DS}/seed{seed}/ours/screener.pkl")
    if p is None:
        raise FileNotFoundError("stage-O artefacts not attached")
    base = os.path.dirname(p)
    rp = np.load(os.path.join(base, "ref_preds.npz"))
    art = {"yhat": {k: rp[k].astype(np.int64) for k in rp.files}, "tree": O.load(p), "routers": {}, "specs": {}}
    for key in ("certified", "certified_secure"):
        art["routers"][key] = O.load(os.path.join(base, f"router_{key}.pkl"))
        art["specs"][key] = O.load(os.path.join(base, f"spec_{key}.pkl"))
    return art


def g_model(seed, name):
    p = find_one(f"/kaggle/input/**/{DS}/seed{seed}/models/{name}.pkl") or find_one(f"g_out/{DS}/seed{seed}/models/{name}.pkl")
    return load_pickle(p) if p else None


def all_test_preds(seed):
    """test predictions of every method saved by stages G and C (merged)"""
    out = {}
    for f in sorted(glob.glob(f"/kaggle/input/**/{DS}/seed{seed}/g_preds.npz", recursive=True) +
                    glob.glob(f"/kaggle/input/**/{DS}/seed{seed}/c_preds.npz", recursive=True) +
                    glob.glob(f"g_out/{DS}/seed{seed}/*_preds.npz")):
        z = np.load(f)
        out.update({k: z[k] for k in z.files if k not in ("sub", "count_test")})
    return out


def make_router(budgets=B, secure=False, use_labels=True, tree=None, cls=CertifiedRouter, **kw):
    return cls(tree, benign_index=BENIGN, delta=budgets["delta"], eps_miss=budgets["eps_miss"],
               eps_cons=budgets["eps_cons"], eps_recall=budgets["eps_recall"] if use_labels else None,
               secure=secure, **kw)


def data_budgets(router_like_tree, y, delta_test):
    """CERTA's per-class budgets for a calibration sample (same rule and level as the certified procedure)."""
    r = make_router(tree=router_like_tree)
    return r.class_budgets(y, delta_test)


# ============================================================================ routers for the extra procedures
class FactorRouter(CertifiedRouter):
    """eps_k = max(eps_recall, factor * eps_min(n_k)); factor 2 is the published rule."""
    factor = 2.0

    def class_budgets(self, y, delta):
        if y is None or self.eps_recall is None:
            return {}
        return {k: float(min(max(self.eps_recall, self.factor * min_certifiable_eps(int((y == k).sum()), delta, self.pvalue)), 1.0))
                for k in self._recall_classes(y)}


class CondMissRouter(CertifiedRouter):
    """Miss risk conditional on the expert flagging an attack: P(exit benign | f_R != benign) <= eps_miss.
    Label-free; tested with n = number of expert-flagged calibration flows."""

    def _risks_along_path(self, X_b, yhat_expert_b, y_b=None, leaf_b=None):
        risks, ef = super()._risks_along_path(X_b, yhat_expert_b, y_b, leaf_b)
        rate, n, eps = risks["miss"]
        nf = int((yhat_expert_b != self.benign).sum())
        risks["miss"] = (rate * n / max(nf, 1), nf, eps)
        return risks, ef


def prefix_curves(router, order, lb, eb, yb, class_eps):
    L = len(order)
    pos = np.full(len(router.leaf_class_), -1, dtype=np.int64)
    pos[order] = np.arange(L)
    p = pos[lb]
    lp = router.leaf_class_[lb]
    n = len(lb)
    out = [("miss", _cum(p, (lp == BENIGN) & (eb != BENIGN), L), n, router.eps_miss),
           ("cons", _cum(p, lp != eb, L), n, router.eps_cons)]
    for k, e in class_eps.items():
        mk = yb == k
        nk = int(mk.sum())
        if nk:
            out.append((f"recall_{k}", _cum(p, mk & (eb == k) & (lp != k), L), nk, e))
    return out


def proc_plugin_margin(tree, st_a, lb, eb, yb, class_eps, margin):
    """longest prefix of the A:feasible_budget order whose empirical risk (+ margin(n)) is within budget"""
    r = make_router(tree=tree)
    r.class_eps_ = class_eps
    r.order_from_stats(st_a, "feasible_budget", n_test=len(lb), delta_test=r.delta)
    ok = np.ones(len(r.order_), dtype=bool)
    for _, c, n, e in prefix_curves(r, r.order_, lb, eb, yb, class_eps):
        ok &= c / n + margin(n) <= e
    bad = np.flatnonzero(~ok)
    j = int(bad[0]) if len(bad) else len(r.order_)
    mask = np.zeros(len(r.leaf_class_), dtype=bool)
    mask[r.order_[:j]] = True
    r.exit_mask_ = mask
    return r


def proc_union_prefix(tree, st_a, lb, eb, yb, class_eps):
    """one order (A:budget, no feasibility pass); every prefix tested at delta / L (Bonferroni); keep the longest
    rejected prefix (valid without fixed-sequence ordering)"""
    r = make_router(tree=tree)
    r.class_eps_ = class_eps
    r.order_from_stats(st_a, "budget")
    L = len(r.order_)
    alpha = B["delta"] / max(L, 1)
    P = np.zeros(L)
    for _, c, n, e in prefix_curves(r, r.order_, lb, eb, yb, class_eps):
        P = np.maximum(P, pvalues_vec(c, n, e))
    rej = np.flatnonzero(P <= alpha)
    j = int(rej[-1] + 1) if len(rej) else 0
    mask = np.zeros(len(r.leaf_class_), dtype=bool)
    mask[r.order_[:j]] = True
    r.exit_mask_ = mask
    return r


def proc_per_leaf(tree, lb, eb, yb, class_eps):
    """admit every leaf whose Clopper-Pearson upper bounds on its conditional loss rates (disagreement, miss, and
    class-k loss among its class-k flows) are within budget; union bound over leaves x risks. Conditional rates
    within budget in every admitted leaf imply the aggregate risks are within budget."""
    r = make_router(tree=tree)
    r.class_eps_ = class_eps
    nn = len(r.leaf_class_)
    leaves = r.leaves_
    lp = r.leaf_class_[lb]
    n_l = np.bincount(lb, minlength=nn).astype(float)
    alpha = B["delta"] / (len(leaves) * (2 + len(class_eps)))

    def upper(x, n):
        with np.errstate(invalid="ignore", divide="ignore"):
            u = beta.ppf(1 - alpha, x + 1, np.maximum(n - x, 1e-12))
        return np.where(n > 0, u, 1.0)

    ok = upper(np.bincount(lb, weights=(lp != eb).astype(float), minlength=nn), n_l) <= B["eps_cons"]
    ok &= upper(np.bincount(lb, weights=((lp == BENIGN) & (eb != BENIGN)).astype(float), minlength=nn), n_l) <= B["eps_miss"]
    for k, e in class_eps.items():
        mk = yb == k
        nk_l = np.bincount(lb[mk], minlength=nn).astype(float)
        lk = np.bincount(lb[mk], weights=((eb[mk] == k) & (lp[mk] != k)).astype(float), minlength=nn)
        ok &= (nk_l == 0) | (upper(lk, nk_l) <= e)
    mask = np.zeros(nn, dtype=bool)
    mask[leaves[ok[leaves] & (n_l[leaves] > 0)]] = True
    r.exit_mask_ = mask
    return r


def run_procedure(name, tree, la, ea, ya, lb, eb, yb, split_seed):
    class_eps = data_budgets(tree, yb, B["delta"] / len(STARTS))
    st_a = make_router(tree=tree).stats_from_leaves(la, ea, ya)
    if name == "plugin_nominal":
        r = make_router(tree=tree)
        plugin_router(r, la, ea, ya, lb, eb, yb)
    elif name == "plugin_datadet":
        r = proc_plugin_margin(tree, st_a, lb, eb, yb, class_eps, lambda n: 0.0)
    elif name == "hoeffding":
        r = proc_plugin_margin(tree, st_a, lb, eb, yb, class_eps, lambda n: np.sqrt(np.log(1 / B["delta"]) / (2 * n)))
    elif name == "union_prefix":
        r = proc_union_prefix(tree, st_a, lb, eb, yb, class_eps)
    elif name == "union_prefix_own":
        # same procedure with budgets that its own test level can certify: eps_k = max(eps_rec, 2 eps_min(n_k)) at
        # level delta / L (L = number of leaves), judged against those budgets
        L = int((tree.tree_.children_left == -1).sum())
        own = data_budgets(tree, yb, B["delta"] / L)
        r = proc_union_prefix(tree, st_a, lb, eb, yb, own)
        r.class_eps_ = own
        return r
    elif name == "per_leaf_cp":
        r = proc_per_leaf(tree, lb, eb, yb, class_eps)
    elif name == "marginal_one":       # after Jazbec et al. 2024: one confidence order, one marginal risk
        r = make_router(budgets={**B, "eps_miss": 1.0}, use_labels=False, tree=tree)
        r.fit_multistart_leaves(la, ea, None, lb, eb, None, starts=(("A", "agreement"),), split_seed=split_seed)
    elif name == "marginal_multi":     # after Jang et al. 2026: several orders, marginal risks only
        r = make_router(use_labels=False, tree=tree)
        r.fit_multistart_leaves(la, ea, None, lb, eb, None, starts=STARTS, split_seed=split_seed)
    elif name == "certa":
        r = make_router(tree=tree)
        r.fit_multistart_leaves(la, ea, ya, lb, eb, yb, starts=STARTS, split_seed=split_seed)
    else:
        raise ValueError(name)
    r.class_eps_ = class_eps          # judge every procedure against CERTA's per-class budgets
    return r


# ============================================================================ tasks
def task_perclass(d, art, seed):
    yte, yhat = d["test"]["y"], art["yhat"]["test"]
    tree, r = art["tree"], art["routers"]["certified"]
    lt = tree.apply(d["test"]["X"])
    ex, lp = r.exit_mask_[lt], r.leaf_class_[lt]
    dte = ~ex
    slow = yhat.copy()
    if dte.any():
        slow[dte] = art["specs"]["certified"].predict(d["test"]["X"][dte])
    final = np.where(ex, lp, slow)
    final_ref = np.where(ex, lp, yhat)
    nB = np.bincount(d["cal_b"]["y"], minlength=len(d["classes"]))
    rows = []
    for k, name in enumerate(d["classes"]):
        mk = yte == k
        n = int(mk.sum())
        rows.append({"cls": k, "name": name, "n_cal_b": int(nB[k]), "n_test": n, "eps_k": (r.class_eps_ or {}).get(k),
                     "loss_vs_expert": float(np.mean((yhat[mk] == k) & ex[mk] & (lp[mk] != k))) if n else None,
                     "succ_expert": int(np.sum(yhat[mk] == k)), "succ_refslow": int(np.sum(final_ref[mk] == k)),
                     "succ_deployed": int(np.sum(final[mk] == k)), "exit_rate": float(ex[mk].mean()) if n else None,
                     "fastpath_cleared_attack": float(np.mean(ex[mk] & (lp[mk] == BENIGN))) if (n and k != BENIGN) else None})
    return {"classes": rows}


def task_certproc(d, art, seed):
    tree = art["tree"]
    yhat = art["yhat"]
    la = tree.apply(d["cal_a"]["X"])
    lpool = np.concatenate([tree.apply(d["cal_b"]["X"]), tree.apply(d["test"]["X"])])
    ypool = np.concatenate([d["cal_b"]["y"], d["test"]["y"]])
    epool = np.concatenate([yhat["cal_b"], yhat["test"]])
    R = CFG.get("certproc_R", 200)
    procs = CFG.get("procedures", ["plugin_nominal", "plugin_datadet", "hoeffding", "union_prefix", "per_leaf_cp",
                                   "marginal_one", "marginal_multi"])
    n_cal = len(d["cal_b"]["y"])
    rng = np.random.default_rng(seed)       # same re-splits as the published validation (same seed, same rng use)
    rows = {p: [] for p in procs}
    t0 = time.time()
    for rep in range(R):
        perm = rng.permutation(len(lpool))
        cal, ev = perm[:n_cal], perm[n_cal:]
        for p in procs:
            r = run_procedure(p, tree, la, yhat["cal_a"], d["cal_a"]["y"], lpool[cal], epool[cal], ypool[cal], seed * 1000 + rep)
            res = realised_router(r, lpool[ev], epool[ev], ypool[ev], BENIGN)
            ce = np.array(list((r.class_eps_ or {}).values())) if r.class_eps_ else np.array([np.nan])
            rows[p].append({"median_eps": float(np.median(ce)), "classes_at_eps_rec": float(np.sum(ce <= B["eps_recall"] + 1e-12)),
                            "exit_rate": res["exit_rate"], "miss": res["miss"], "cons": res["cons"],
                            "viol_miss": res["miss"] > B["eps_miss"], "viol_cons": res["cons"] > B["eps_cons"],
                            "viol_recall": res["recall_worst_excess"] > 0})
        if rep % 20 == 0:
            log(seed, "certproc rep", rep, f"{time.time() - t0:.0f}s")
    out = {}
    for p, rr in rows.items():
        out[p] = {k: float(np.mean([x[k] for x in rr])) for k in rr[0]}
        out[p]["viol_any"] = float(np.mean([x["viol_miss"] or x["viol_cons"] or x["viol_recall"] for x in rr]))
        out[p]["exit_rate_sd"] = float(np.std([x["exit_rate"] for x in rr]))
        out[p]["R"] = R
    return out


def task_factor(d, art, seed):
    tree, yhat = art["tree"], art["yhat"]
    la, lb, lt = tree.apply(d["cal_a"]["X"]), tree.apply(d["cal_b"]["X"]), tree.apply(d["test"]["X"])
    lpool = np.concatenate([lb, lt])
    ypool = np.concatenate([d["cal_b"]["y"], d["test"]["y"]])
    epool = np.concatenate([yhat["cal_b"], yhat["test"]])
    out = {}
    for f in CFG.get("factors", [1.0, 2.0, 3.0, 4.0]):
        cls = type("F", (FactorRouter,), {"factor": float(f)})
        r = make_router(tree=tree, cls=cls)
        r.fit_multistart_leaves(la, yhat["cal_a"], d["cal_a"]["y"], lb, yhat["cal_b"], d["cal_b"]["y"], starts=STARTS, split_seed=seed)
        rr = realised_router(r, lt, yhat["test"], d["test"]["y"], BENIGN)
        eps = np.array(list((r.class_eps_ or {}).values()))
        entry = {"exit_rate_test": rr["exit_rate"], "realised": rr, "classes_at_eps_rec": int(np.sum(eps <= B["eps_recall"] + 1e-12)),
                 "median_eps": float(np.median(eps)), "max_eps": float(np.max(eps)),
                 "matches_deployed": bool(np.array_equal(r.exit_mask_, art["routers"]["certified"].exit_mask_)) if f == 2.0 else None}
        # re-split validation (same protocol as Table 5, fewer repetitions)
        rng = np.random.default_rng(seed)
        viol = []
        exits = []
        for rep in range(CFG.get("factor_R", 100)):
            perm = rng.permutation(len(lpool))
            cal, ev = perm[:len(lb)], perm[len(lb):]
            r2 = make_router(tree=tree, cls=cls)
            r2.fit_multistart_leaves(la, yhat["cal_a"], d["cal_a"]["y"], lpool[cal], epool[cal], ypool[cal], starts=STARTS,
                                     split_seed=seed * 1000 + rep)
            x = realised_router(r2, lpool[ev], epool[ev], ypool[ev], BENIGN)
            viol.append(x["miss"] > B["eps_miss"] or x["cons"] > B["eps_cons"] or x["recall_worst_excess"] > 0)
            exits.append(x["exit_rate"])
        entry.update({"resplit_viol_any": float(np.mean(viol)), "resplit_exit_rate": float(np.mean(exits)), "resplit_R": len(viol)})
        out[str(f)] = entry
        log(seed, "factor", f, {k: entry[k] for k in ("exit_rate_test", "classes_at_eps_rec", "resplit_viol_any")})
    return out


def task_baserate(d, art, seed):
    tree, yhat = art["tree"], art["yhat"]
    X, y = d["test"]["X"], d["test"]["y"]
    lt = tree.apply(X)
    la, lb = tree.apply(d["cal_a"]["X"]), tree.apply(d["cal_b"]["X"])
    routers = {"efficient": art["routers"]["certified"], "secure": art["routers"]["certified_secure"]}
    for eps in CFG.get("cond_miss_eps", [0.01]):
        r = make_router(budgets={**B, "eps_miss": eps}, tree=tree, cls=CondMissRouter)
        r.fit_multistart_leaves(la, yhat["cal_a"], d["cal_a"]["y"], lb, yhat["cal_b"], d["cal_b"]["y"], starts=STARTS, split_seed=seed)
        routers[f"cond_miss_{eps}"] = r
    att = y != BENIGN
    out = {"attack_share_benchmark": float(att.mean()), "policies": {}}
    # per-class exit/clearance rates: valid under any class mix (stratified resampling keeps them)
    for key, r in routers.items():
        ex, lp = r.exit_mask_[lt], r.leaf_class_[lt]
        clear_fast = ex & (lp == BENIGN) & att
        # end-to-end clearance of the deployed detector (fast path or specialist says benign)
        if key in ("efficient", "secure"):
            spec = art["specs"]["certified" if key == "efficient" else "certified_secure"]
            final = lp.copy()
            if (~ex).any():
                final[~ex] = spec.predict(X[~ex])
            clear_e2e = float(np.mean(final[att] == BENIGN))
        else:
            clear_e2e = None
        exit_benign = float(ex[~att].mean())
        exit_attack = float(ex[att].mean())
        shares = {}
        for pi in CFG.get("attack_shares", [0.1, 0.01, 0.001]):
            shares[str(pi)] = (1 - pi) * exit_benign + pi * exit_attack
        out["policies"][key] = {"fastpath_clearance_of_attacks": float(clear_fast.sum() / max(att.sum(), 1)),
                                "end_to_end_attack_to_benign": clear_e2e, "exit_rate_benign": exit_benign,
                                "exit_rate_attack": exit_attack, "exit_rate_benchmark": float(ex.mean()),
                                "fastpath_share_at_attack_share": shares,
                                "realised_cond_miss": float(np.sum(ex & (lp == BENIGN) & (yhat["test"] != BENIGN)) /
                                                            max(np.sum(yhat["test"] != BENIGN), 1))}
    return out


# ------------------------------------------------------------------ evasion
def masks_for(feats):
    ctrl = np.array([bool(re.search(CONTROLLABLE[DS], f)) for f in feats])
    inc = np.array([bool(re.search(INCREASE_ONLY[DS], f)) for f in feats])
    return ctrl, inc & ctrl


def box_distance(X, lo, hi, scale, ctrl=None, inc=None):
    """L-inf distance (in sd units) from each row of X to each box; inf where the box is unreachable under the
    realisability constraints (frozen features outside the box, or increase-only features above it)."""
    gap_lo = np.maximum(lo[None] - X[:, None], 0)     # need to increase
    gap_hi = np.maximum(X[:, None] - hi[None], 0)     # need to decrease
    dist = ((gap_lo + gap_hi) / scale).max(2)
    if ctrl is not None:
        bad = ((gap_lo + gap_hi) > 0) & ~ctrl[None, None, :]
        bad |= (gap_hi > 0) & inc[None, None, :]
        dist = np.where(bad.any(2), np.inf, dist)
    return dist


def tree_evasion(tree, benign_leaves, X, scale, taus, final_predict, ctrl=None, inc=None, k=10, chunk=None,
                 direct_leaves=None, radii=False):
    """smallest tau at which some projection onto a benign leaf (k nearest) is labelled benign by final_predict;
    leaves in direct_leaves succeed without consulting final_predict (benign exit leaves of the fast path)"""
    lo, hi = leaf_boxes(tree)
    lo, hi = lo[benign_leaves], hi[benign_leaves]
    if chunk is None:                      # keep the (chunk x leaves x features) work arrays near 150 MB
        chunk = int(max(1, min(64, 6e6 // max(1, len(benign_leaves) * X.shape[1]))))
    best = np.full(len(X), np.inf)
    direct = set(direct_leaves.tolist()) if direct_leaves is not None else set()
    if direct_leaves is not None and len(direct_leaves):
        # exact distance to the nearest leaf that answers benign on its own (e.g. a benign exit leaf), over ALL such
        # leaves, as in lib/evasion.evasion_curve; the k-nearest search below adds leaves that need the slow path
        lo_all, hi_all = leaf_boxes(tree)
        lo_d, hi_d = lo_all[direct_leaves], hi_all[direct_leaves]
        ch = int(max(1, min(64, 6e6 // max(1, len(direct_leaves) * X.shape[1]))))
        for a in range(0, len(X), ch):
            best[a:a + ch] = box_distance(X[a:a + ch].astype(np.float64), lo_d, hi_d, scale, ctrl, inc).min(1)
    for a in range(0, len(X), chunk):
        Xa = X[a:a + chunk].astype(np.float64)
        dist = box_distance(Xa, lo, hi, scale, ctrl, inc)
        kk = min(k, dist.shape[1])
        near = np.argpartition(dist, kk - 1, axis=1)[:, :kk]
        for i in range(len(Xa)):
            cand = [(dist[i, j], benign_leaves[j], j) for j in near[i] if np.isfinite(dist[i, j])]
            cand.sort()
            for dd, leaf, jj in cand:
                if dd >= best[a + i]:
                    break
                if leaf in direct:
                    best[a + i] = min(best[a + i], dd)
                    break
                Pj = _project(Xa[i:i + 1], lo[jj][None], hi[jj][None])
                if final_predict(Pj)[0] == BENIGN:
                    best[a + i] = min(best[a + i], dd)
                    break
    if radii:
        return best
    return {str(t): float(np.mean(best <= t)) for t in taus}


def query_evasion(predict, score_benign, X, scale, tau, rng, ctrl=None, inc=None, steps=20, pop=50):
    """score-guided random search inside the L-inf ball (sd units); <= steps*pop queries per flow"""
    d = X.shape[1]
    movable = np.ones(d, dtype=bool) if ctrl is None else ctrl
    ok = 0
    for x in X:
        if predict(x[None])[0] == BENIGN:
            ok += 1
            continue
        best, bs = x.copy(), score_benign(x[None])[0]
        lo_b = x - tau * scale
        if inc is not None:
            lo_b = np.where(inc, x, lo_b)
        hi_b = x + tau * scale
        lo_b, hi_b = np.where(movable, lo_b, x), np.where(movable, hi_b, x)
        hit = False
        for _ in range(steps):
            S = rng.uniform(-1, 1, size=(pop, d)) * (tau * scale)
            C = np.clip(best[None] + S * rng.uniform(0.1, 1.0, size=(pop, 1)), lo_b, hi_b).astype(np.float32)
            pr = predict(C)
            if np.any(pr == BENIGN):
                hit = True
                break
            sc = score_benign(C)
            j = int(np.argmax(sc))
            if sc[j] > bs:
                best, bs = C[j].astype(np.float64), sc[j]
        ok += hit
    return ok / max(len(X), 1)


def task_evasion(d, art, seed):
    ev = CFG.get("evasion", {})
    X, y = d["test"]["X"], d["test"]["y"]
    yhat = art["yhat"]["test"]
    att = np.flatnonzero((y != BENIGN) & (yhat != BENIGN))
    att = att[M._stratified_cap(y[att], ev.get("n", 2000), seed)]
    Xa = X[att]
    scale = np.maximum(d["train"]["X"].std(0), 1e-9)
    taus = ev.get("taus", [0.5, 2.0])
    ctrl, inc = masks_for(d["features"])
    tree = art["tree"]
    leaves = np.flatnonzero(tree.tree_.children_left == -1)
    out = {"n_attack_flows": int(len(att)), "controllable_features": [f for f, c in zip(d["features"], ctrl) if c],
           "increase_only_features": [f for f, c in zip(d["features"], inc) if c], "settings": {}}
    # standalone decision tree (same configuration as the baseline in Table 3)
    dt = make_model("DecisionTree", d, CFG.get("model_kwargs", {}))
    dt.fit(d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"], len(d["classes"]), seed=seed)
    dtt = dt.m
    dt_leaves = np.flatnonzero(dtt.tree_.children_left == -1)
    dt_cls = dtt.classes_[np.argmax(dtt.tree_.value[dt_leaves, 0, :], axis=1)]
    dt_benign = dt_leaves[dt_cls == BENIGN]
    r_eff, r_sec = art["routers"]["certified"], art["routers"]["certified_secure"]
    lc = r_eff.leaf_class_
    benign_leaves = leaves[lc[leaves] == BENIGN]
    benign_exit = benign_leaves[r_eff.exit_mask_[benign_leaves]]
    spec_eff = art["specs"]["certified"].predict
    spec_sec = art["specs"]["certified_secure"].predict

    def certa_eff_predict(Z):
        ex, lp = r_eff.route(Z)
        out_ = lp.copy()
        if (~ex).any():
            out_[~ex] = spec_eff(Z[~ex])
        return out_

    def certa_sec_predict(Z):
        ex, lp = r_sec.route(Z)
        out_ = lp.copy()
        if (~ex).any():
            out_[~ex] = spec_sec(Z[~ex])
        return out_

    xgb = g_model(seed, "XGBoost")
    expert = g_model(seed, CFG.get("expert", "XGBvec"))
    rng = np.random.default_rng(seed)
    nq = min(ev.get("n_query", 500), len(Xa))
    for setting, cc, ii in (("free", None, None), ("realisable", ctrl, inc)):
        res = {}
        res["certa_efficient"] = tree_evasion(tree, benign_leaves, Xa, scale, taus, certa_eff_predict, cc, ii, direct_leaves=benign_exit)
        res["certa_secure"] = tree_evasion(tree, benign_leaves, Xa, scale, taus, certa_sec_predict, cc, ii)
        res["decision_tree"] = tree_evasion(dtt, dt_benign, Xa, scale, taus, lambda Z: dtt.predict(Z), cc, ii, direct_leaves=dt_benign)
        for name, m in (("xgboost", xgb), ("expert", expert)):
            if m is None:
                continue
            pf = m.cpu_predict_fn() if hasattr(m, "cpu_predict_fn") else m.predict
            pred = lambda Z, m=m: m.predict(Z)
            score = lambda Z, m=m: m.predict_proba(Z)[:, BENIGN]
            # (a) transfer of the screener-guided projections; (b) score-guided random search
            res[f"{name}_transfer"] = tree_evasion(tree, benign_leaves, Xa, scale, taus, pred, cc, ii)
            res[f"{name}_query"] = {str(t): query_evasion(pred, score, Xa[:nq], scale, t, rng, cc, ii) for t in taus}
        out["settings"][setting] = res
        log(seed, "evasion", setting, res)
    return out


def _macro_f1_from_counts(cnt, K):
    """macro-F1 (over classes present in y) from a K x K confusion count matrix (rows y, cols prediction)"""
    tp = np.diag(cnt)
    support = cnt.sum(1)
    pred = cnt.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(support + pred > 0, 2 * tp / (support + pred), 0.0)
    return float(f1[support > 0].mean())


def task_bootstrap(d, art, seed):
    """paired bootstrap over test flows, done exactly and fast by multinomial resampling of the
    (label, CERTA prediction, baseline prediction) cells"""
    P = all_test_preds(seed)
    y = d["test"]["y"].astype(np.int64)
    K = len(d["classes"])
    if "Ours" not in P:
        return {"error": "no c_preds with Ours attached"}
    ours = P["Ours"].astype(np.int64)
    rng = np.random.default_rng(777 + seed)
    Bn = CFG.get("bootstrap_B", 1000)
    out, arrays = {}, {}
    for name in CFG.get("bootstrap_methods", ["XGBoost", "CatBoost", "TabM", "RandomForest"]):
        if name not in P:
            continue
        pb = P[name].astype(np.int64)
        cell = (y * K + ours) * K + pb
        u, c = np.unique(cell, return_counts=True)
        yy, oo, bb = u // (K * K), (u // K) % K, u % K
        def mf(w):
            co = np.zeros((K, K)); cb = np.zeros((K, K))
            np.add.at(co, (yy, oo), w); np.add.at(cb, (yy, bb), w)
            return _macro_f1_from_counts(co, K) - _macro_f1_from_counts(cb, K)
        base = mf(c.astype(float))
        W = rng.multinomial(len(y), c / c.sum(), size=Bn)
        diffs = np.array([mf(w.astype(float)) for w in W])
        out[name] = {"diff": base, "lo": float(np.percentile(diffs, 2.5)), "hi": float(np.percentile(diffs, 97.5))}
        arrays[name] = diffs.astype(np.float32)
        log(seed, "bootstrap", name, out[name])
    np.savez_compressed(os.path.join(out_dir(DS, f"seed{seed}"), "r_bootstrap.npz"), **arrays)
    return out


# ------------------------------------------------------------------ revision 2
def task_export(d, art, seed, pos=None):
    extra = {}
    if pos is not None:
        for sp in ("cal_b", "test"):
            extra[f"pos_{sp}"] = np.array([pos.get(int(x), (np.nan, -1))[0] for x in d[sp]["h"]], dtype=np.float32)
            extra[f"scen_{sp}"] = np.array([pos.get(int(x), (np.nan, -1))[1] for x in d[sp]["h"]], dtype=np.int32)
    export_leaves(d, art, os.path.join(out_dir(DS, f"seed{seed}"), "leaves.npz"), extra)
    return {"ok": True}


def task_evasion3(d, art, seed):
    """Same query attack on every model (standalone tree, XGBoost, reference expert, CERTA efficient / secure), plus the
    projections; per-flow outcomes are saved so that attacks can be combined and compared flow by flow."""
    ev = CFG["evasion"]
    X, y = d["test"]["X"], d["test"]["y"]
    yhat = art["yhat"]["test"]
    att = np.flatnonzero((y != BENIGN) & (yhat != BENIGN))
    att = att[M._stratified_cap(y[att], ev.get("n", 2000), seed)]      # same flows as Tables 8 and 16
    Xa = X[att]
    scale = np.maximum(d["train"]["X"].std(0), 1e-9)
    taus = ev["taus"]
    ctrl, inc = masks_for(d["features"])
    tree = art["tree"]
    leaves = np.flatnonzero(tree.tree_.children_left == -1)
    r_eff, r_sec = art["routers"]["certified"], art["routers"]["certified_secure"]
    lc = r_eff.leaf_class_
    benign_leaves = leaves[lc[leaves] == BENIGN]
    benign_exit = benign_leaves[r_eff.exit_mask_[benign_leaves]]
    dt = make_model("DecisionTree", d, CFG.get("model_kwargs", {}))
    dt.fit(d["train"]["X"], d["train"]["y"], d["val"]["X"], d["val"]["y"], len(d["classes"]), seed=seed)
    dtt = dt.m
    dt_leaves = np.flatnonzero(dtt.tree_.children_left == -1)
    dt_cls = dtt.classes_[np.argmax(dtt.tree_.value[dt_leaves, 0, :], axis=1)]
    dt_benign = dt_leaves[dt_cls == BENIGN]
    xgb, expert = g_model(seed, "XGBoost"), g_model(seed, CFG.get("expert", "XGBvec"))

    def ps(m):
        def f(Z):
            P = m.predict_proba(Z)
            return np.argmax(P, axis=1), P[:, BENIGN]
        return f

    bcol = int(np.flatnonzero(dtt.classes_ == BENIGN)[0])

    def dt_ps(Z):
        P = dtt.predict_proba(Z)
        return dtt.classes_[np.argmax(P, axis=1)], P[:, bcol]

    f_exp, f_xgb = ps(expert), ps(xgb)
    f_eff = certa_predict_score(r_eff, tree, art["specs"]["certified"], BENIGN)
    f_sec = certa_predict_score(r_sec, tree, art["specs"]["certified_secure"], BENIGN)
    # sanity: the wrappers reproduce the deployed detectors
    log(seed, "expert wrapper agreement with stage O:", float(np.mean(f_exp(Xa)[0] == yhat[att])))
    flows = {"att": att.astype(np.int32), "y": y[att].astype(np.int16)}
    summ = {"n": int(len(att)), "steps": 20, "pop": 50, "taus": taus, "clean": {}, "rate": {}}
    for nm, f in (("decision_tree", dt_ps), ("xgboost", f_xgb), ("expert", f_exp), ("certa_efficient", f_eff), ("certa_secure", f_sec)):
        summ["clean"][nm] = float(np.mean(f(Xa)[0] == BENIGN))
    for setting, cc, ii in (("free", None, None), ("realisable", ctrl, inc)):
        rad = {"certa_efficient": tree_evasion(tree, benign_leaves, Xa, scale, taus, lambda Z: f_eff(Z)[0], cc, ii,
                                               direct_leaves=benign_exit, radii=True),
               "certa_secure": tree_evasion(tree, benign_leaves, Xa, scale, taus, lambda Z: f_sec(Z)[0], cc, ii, radii=True),
               "expert": tree_evasion(tree, benign_leaves, Xa, scale, taus, lambda Z: f_exp(Z)[0], cc, ii, radii=True),
               "xgboost": tree_evasion(tree, benign_leaves, Xa, scale, taus, lambda Z: f_xgb(Z)[0], cc, ii, radii=True),
               "decision_tree": tree_evasion(dtt, dt_benign, Xa, scale, taus, lambda Z: dtt.predict(Z), cc, ii,
                                             direct_leaves=dt_benign, radii=True)}
        for nm, b in rad.items():
            flows[f"{setting}|{nm}|proj"] = b.astype(np.float32)
            summ["rate"][f"{setting}|{nm}|proj"] = {str(t): float(np.mean(b <= t)) for t in taus}
        log(seed, setting, "projections done")
        for t in taus:
            jobs = [("decision_tree", "query", dt_ps), ("expert", "query", f_exp), ("certa_efficient", "query", f_eff),
                    ("certa_secure", "query", f_sec), ("certa_efficient", "query_expert", guided(f_eff, f_exp)),
                    ("certa_secure", "query_expert", guided(f_sec, f_exp))]
            if t in ev.get("xgb_taus", [0.5, 2.0]):
                jobs.append(("xgboost", "query", f_xgb))
            for nm, atk, f in jobs:
                t0 = time.time()
                ok, used = query_attack(f, Xa, BENIGN, scale, float(t), 1000 * seed + 7, cc, ii)
                flows[f"{setting}|{nm}|{atk}|{t}"] = ok
                summ["rate"].setdefault(f"{setting}|{nm}|{atk}", {})[str(t)] = float(ok.mean())
                log(seed, setting, t, nm, atk, f"{ok.mean():.3f}", f"{time.time() - t0:.0f}s")
        np.savez_compressed(os.path.join(out_dir(DS, f"seed{seed}"), "evasion3_flows.npz"), **flows)
        save_json(summ, DS, f"seed{seed}", "r_evasion3.json")
    return summ


def iiot_positions():
    """relative position (0 = start, 1 = end) of every later-period window within its scenario, by vector hash,
    re-derived from the raw DataSense CSVs exactly as in prep-ciciiot2025"""
    import pandas as pd
    from prep_common import canonical_hash
    files = sorted(glob.glob("/kaggle/input/**/*_samples_1sec.csv", recursive=True))
    if not files:
        raise FileNotFoundError("raw DataSense CSVs not attached")
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    drop = set(CFG["iiot_drop"]) | {"label_full", "label1", "label2", "label3", "label4"}
    feats = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feats].to_numpy(np.float32)
    ok = np.isfinite(X).all(1)
    scen = df["label_full"].astype(str).to_numpy()[ok]
    ts = pd.to_datetime(df["timestamp_start"], errors="coerce").astype("int64").to_numpy()[ok]
    h = canonical_hash(X[ok])
    pos = {}
    for sid, s in enumerate(np.unique(scen)):
        ii = np.flatnonzero(scen == s)
        o = ii[np.argsort(ts[ii], kind="stable")]
        cut = int(np.ceil(0.65 * len(o)))
        later = o[cut:]
        rel = np.arange(len(later)) / max(len(later) - 1, 1)
        for hh, rr in zip(h[later], rel):
            if hh not in pos or rr < pos[hh][0]:
                pos[hh] = (rr, sid)
    return pos, feats


def task_chrono(d, art, seed, pos):
    tree, yhat = art["tree"], art["yhat"]
    X = np.vstack([d["cal_b"]["X"], d["test"]["X"]])
    y = np.concatenate([d["cal_b"]["y"], d["test"]["y"]])
    e = np.concatenate([yhat["cal_b"], yhat["test"]])
    h = np.concatenate([d["cal_b"]["h"], d["test"]["h"]])
    p = np.array([pos.get(int(x), (np.nan, -1))[0] for x in h])
    found = np.isfinite(p)
    thirds = [found & (p < 1 / 3), found & (p >= 1 / 3) & (p < 2 / 3), found & (p >= 2 / 3)]
    la = tree.apply(d["cal_a"]["X"])
    lX = tree.apply(X)
    out = {"matched_share": float(found.mean()), "part_sizes": [int(t.sum()) for t in thirds], "policies": {}}
    for labelled in (True, False):
        r = make_router(use_labels=labelled, tree=tree)
        m0 = thirds[0]
        r.fit_multistart_leaves(la, yhat["cal_a"], d["cal_a"]["y"] if labelled else None, lX[m0], e[m0],
                                y[m0] if labelled else None, starts=STARTS, split_seed=seed)
        key = "labels" if labelled else "label_free"
        out["policies"][key] = {}
        for i, m in enumerate(thirds):
            rr = realised_router(r, lX[m], e[m], y[m], BENIGN)
            rr["viol"] = bool(rr["miss"] > B["eps_miss"] or rr["cons"] > B["eps_cons"] or (labelled and rr["recall_worst_excess"] > 0))
            out["policies"][key][f"part{i + 1}"] = rr
        # reference: the deployed exit set (certified on the random half of the whole later period)
    for i, m in enumerate(thirds):
        out.setdefault("deployed", {})[f"part{i + 1}"] = realised_router(art["routers"]["certified"], lX[m], e[m], y[m], BENIGN)
    return out


def run_seed(seed, pos=None):
    global BENIGN
    tag = os.path.join(DS, f"seed{seed}")
    seed_everything(seed)
    d = D.load(DS, seed, CFG.get("caps"), pool_mode=CFG.get("pool_mode", "native"))
    BENIGN = d["benign_index"]
    art = ours_artifacts(seed)
    # sanity: the stage-O reference predictions must match the re-derived splits
    assert len(art["yhat"]["test"]) == len(d["test"]["y"]), "split mismatch with stage O"
    save_json({**environment(), "packages": PKG_VERSIONS, "config": CFG}, tag, "r_run_info.json")
    for task in ("export", "perclass", "baserate", "factor", "bootstrap", "chrono", "evasion", "certproc", "evasion3"):
        if task not in TASKS or (task == "chrono" and pos is None):
            continue
        t0 = time.time()
        try:
            res = globals()[f"task_{task}"](d, art, seed, pos) if task in ("chrono", "export") else globals()[f"task_{task}"](d, art, seed)
            res["_seconds"] = time.time() - t0
        except Exception:
            res = {"error": traceback.format_exc()}
            log(seed, task, "FAILED", traceback.format_exc()[-2500:])
        save_json(res, tag, f"r_{task}.json")
        log(seed, task, f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    BENIGN = 0
    pos = None
    if "chrono" in TASKS or ("export" in TASKS and DS == "ciciiot2025"):
        try:
            pos, _ = iiot_positions()
            log("chrono positions", len(pos))
        except Exception:
            log("chrono positions FAILED", traceback.format_exc()[-1500:])
    for s in CFG["seeds"]:
        try:
            run_seed(int(s), pos)
        except Exception:
            log("seed", s, "FAILED", traceback.format_exc())
    log("done")
