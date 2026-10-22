"""Detection metrics for multi-class intrusion detection.

Primary: macro-F1 (each class weighs equally, so rare attacks count). Also MCC, balanced accuracy,
per-class precision/recall/F1, and the operational binary view (benign vs. any attack):
false-positive rate on benign traffic and attack detection rate.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_recall_fscore_support)


def detection_report(y_true, y_pred, class_names, benign_index=None, sample_weight=None):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = np.arange(len(class_names))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0, sample_weight=sample_weight)
    present = s > 0
    rep = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred, sample_weight=sample_weight)),
        "macro_f1": float(f[present].mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", labels=labels,
                                      zero_division=0, sample_weight=sample_weight)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred, sample_weight=sample_weight)),
        "mcc": float(matthews_corrcoef(y_true, y_pred, sample_weight=sample_weight)),
        "per_class": {class_names[k]: {"precision": float(p[k]), "recall": float(r[k]),
                                       "f1": float(f[k]), "support": int(s[k])}
                      for k in labels if s[k] > 0},
    }
    if benign_index is not None:
        w = np.ones(len(y_true)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        tb = y_true == benign_index
        pb = y_pred == benign_index
        rep["benign_fpr"] = float((w * (tb & ~pb)).sum() / max(w[tb].sum(), 1e-12))  # benign flagged as attack
        rep["attack_detection_rate"] = float((w * (~tb & ~pb)).sum() / max(w[~tb].sum(), 1e-12))
        rep["attack_miss_rate"] = 1.0 - rep["attack_detection_rate"]
    return rep


def confusion(y_true, y_pred, n_classes):
    return confusion_matrix(y_true, y_pred, labels=np.arange(n_classes)).tolist()
