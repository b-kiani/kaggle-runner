"""Build and evaluate the certified two-stage detector for a given expert."""
import time

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from certified import CertifiedRouter
from metrics import detection_report


def train_screener(Xtr, target, depth, min_leaf=20, seed=0, class_weight=None):
    return DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_leaf, random_state=seed,
                                  class_weight=class_weight).fit(Xtr, target)


def evaluate_cascade(tree, expert_pred_fn, d, yhat_expert, classes, benign, budgets, order_mode="budget",
                     use_labels=True, secure=False, pvalue="binom"):
    """yhat_expert: dict split -> expert predictions for cal_a, cal_b, test (precomputed)."""
    r = CertifiedRouter(tree, benign_index=benign, delta=budgets["delta"], eps_miss=budgets["eps_miss"],
                        eps_cons=budgets["eps_cons"], eps_recall=budgets["eps_recall"] if use_labels else None,
                        secure=secure, pvalue=pvalue)
    ya = d["cal_a"]["y"] if use_labels else None
    yb = d["cal_b"]["y"] if use_labels else None
    if order_mode == "multi":
        res = r.fit_multistart(d["cal_a"]["X"], yhat_expert["cal_a"], ya, d["cal_b"]["X"], yhat_expert["cal_b"], yb)
    else:
        r.order_leaves(d["cal_a"]["X"], yhat_expert["cal_a"], ya, mode=order_mode)
        res = r.certify(d["cal_b"]["X"], yhat_expert["cal_b"], yb)
    Xte, yte, cnt = d["test"]["X"], d["test"]["y"], d["test"]["count"]
    exits, leaf_pred = r.route(Xte)
    final = np.where(exits, leaf_pred, yhat_expert["test"])
    rep = detection_report(yte, final, classes, benign_index=benign)
    rep_w = detection_report(yte, final, classes, benign_index=benign, sample_weight=cnt)
    ye = yhat_expert["test"]
    realised = {
        "miss": float(np.mean(exits & (leaf_pred == benign) & (ye != benign))),
        "cons": float(np.mean(exits & (leaf_pred != ye))),
    }
    rec = {}
    for k in np.unique(yte):
        mk = yte == k
        loss = float(np.mean((ye[mk] == k) & exits[mk] & (leaf_pred[mk] != k)))
        rec[classes[k]] = {"loss": loss, "budget": res.budgets.get(f"recall_{k}")}
    per_class_exit = {classes[k]: float(exits[yte == k].mean()) for k in np.unique(yte)}
    return {
        "j_hat": int(res.j_hat), "n_candidate_leaves": int(len(res.order)),
        "tree_leaves": int(tree.get_n_leaves()), "tree_depth": int(tree.get_depth()),
        "exit_rate": float(exits.mean()),
        "exit_rate_natural": float((exits * cnt).sum() / cnt.sum()),
        "per_class_exit_rate": per_class_exit,
        "budgets": res.budgets, "realised": realised, "recall_loss": rec,
        "violations": {"miss": realised["miss"] > budgets["eps_miss"],
                       "cons": realised["cons"] > budgets["eps_cons"],
                       "recall": any(v["budget"] is not None and v["loss"] > v["budget"] for v in rec.values())},
        "report": rep, "report_natural": rep_w, "router": r,
    }


def cascade_cpu_fn(router, expert_cpu_fn):
    def f(X):
        exits, pred = router.route(X)
        out = pred.copy()
        d = ~exits
        if d.any():
            out[d] = expert_cpu_fn(X[d])
        return out
    return f


def export_rules(tree, router, features, classes, X_ref, top=20):
    """Human-readable rules of the certified exit leaves carrying the most traffic on X_ref: the
    root-to-leaf conditions of each leaf, merged into one interval per feature."""
    t = tree.tree_
    leaf = tree.apply(X_ref)
    mass = np.bincount(leaf, minlength=t.node_count) / max(len(leaf), 1)
    exit_leaves = np.flatnonzero(router.exit_mask_)
    top_leaves = exit_leaves[np.argsort(-mass[exit_leaves])][:top]
    parent = np.full(t.node_count, -1)
    side = np.zeros(t.node_count, dtype=int)
    for i in range(t.node_count):
        if t.children_left[i] != -1:
            parent[t.children_left[i]], side[t.children_left[i]] = i, 0
            parent[t.children_right[i]], side[t.children_right[i]] = i, 1
    rules = []
    for lf in top_leaves:
        lo, hi = {}, {}
        node = lf
        depth = 0
        while parent[node] != -1:
            pnode = parent[node]
            f, thr = features[t.feature[pnode]], float(t.threshold[pnode])
            if side[node] == 0:
                hi[f] = min(hi.get(f, np.inf), thr)
            else:
                lo[f] = max(lo.get(f, -np.inf), thr)
            node = pnode
            depth += 1
        conds = []
        for f in sorted(set(lo) | set(hi)):
            conds.append({"feature": f, "gt": None if f not in lo else lo[f], "le": None if f not in hi else hi[f]})
        rules.append({"leaf": int(lf), "class": classes[int(router.leaf_class_[lf])], "share": float(mass[lf]),
                      "depth": depth, "conditions": conds})
    exit_share = float(router.exit_mask_[leaf].mean()) if len(leaf) else 0.0
    return {"exit_leaves": int(len(exit_leaves)), "exit_share": exit_share,
            "top_share": float(mass[top_leaves].sum()), "rules": rules}
