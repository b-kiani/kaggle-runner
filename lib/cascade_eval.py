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
        if k == benign:
            continue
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
