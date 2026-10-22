"""Leakage-aware preparation helpers shared by the per-dataset prep kernels.

Output of a prep kernel (one parquet per pool) holds UNIQUE feature vectors only:
  feature columns (float32), y (int16 class id), count (int32 multiplicity in the raw data),
  h (uint64 hash of the canonical vector), pool (str; e.g. 'all', 'train', 'test').
Vectors carrying more than one label are dropped (ambiguous). Experiments derive train / val /
cal-A / cal-B / test splits from `h` and the seed, so the same vector never lands in two splits.
"""
import json
import os

import numpy as np
import pandas as pd


def canonical_hash(X: np.ndarray) -> np.ndarray:
    """Hash rows of a float32 matrix; -0.0 and 0.0 are unified, NaN rows must be removed first."""
    X = np.ascontiguousarray(X, dtype=np.float32) + np.float32(0.0)
    return pd.util.hash_pandas_object(pd.DataFrame(X), index=False).to_numpy(np.uint64)


def dedup_index(h: np.ndarray, y: np.ndarray):
    """Index-level deduplication: first-occurrence row index of every unique vector that carries a
    single label, its multiplicity, and statistics. Works on hashes only (no feature matrix needed)."""
    order = np.lexsort((y, h))
    hs, ys = h[order], y[order]
    n = len(h)
    if n == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), {"rows": 0}
    new_vec = np.ones(n, dtype=bool)
    new_vec[1:] = hs[1:] != hs[:-1]
    vec_id = np.cumsum(new_vec) - 1
    n_vec = int(vec_id[-1] + 1)
    new_pair = new_vec.copy()
    new_pair[1:] |= ys[1:] != ys[:-1]
    labels_per_vec = np.bincount(vec_id, weights=new_pair.astype(np.int64), minlength=n_vec)
    conflicted = labels_per_vec > 1
    first = order[new_vec]
    count = np.bincount(vec_id, minlength=n_vec).astype(np.int64)
    keep = ~conflicted
    stats = {
        "rows": int(n),
        "unique_vectors": n_vec,
        "duplicate_row_rate": float(1 - n_vec / max(n, 1)),
        "conflicted_vectors": int(conflicted.sum()),
        "rows_in_conflicted_vectors": int(count[conflicted].sum()),
        "unique_vectors_kept": int(keep.sum()),
    }
    return first[keep], count[keep], stats


def unique_vectors(X: np.ndarray, y: np.ndarray, h: np.ndarray | None = None):
    """Collapse rows to unique (vector) groups. Returns X_u, y_u, count_u, h_u, stats."""
    if h is None:
        h = canonical_hash(X)
    order = np.lexsort((y, h))
    hs, ys = h[order], y[order]
    n = len(h)
    new_vec = np.ones(n, dtype=bool)
    new_vec[1:] = hs[1:] != hs[:-1]
    vec_id = np.cumsum(new_vec) - 1
    n_vec = int(vec_id[-1] + 1) if n else 0
    new_pair = new_vec.copy()
    new_pair[1:] |= ys[1:] != ys[:-1]
    labels_per_vec = np.bincount(vec_id, weights=new_pair.astype(np.int64), minlength=n_vec)
    conflicted = labels_per_vec > 1
    first = order[new_vec]
    count = np.bincount(vec_id, minlength=n_vec).astype(np.int64)
    keep = ~conflicted
    stats = {
        "rows": int(n),
        "unique_vectors": n_vec,
        "duplicate_row_rate": float(1 - n_vec / max(n, 1)),
        "conflicted_vectors": int(conflicted.sum()),
        "rows_in_conflicted_vectors": int(count[conflicted].sum()),
        "unique_vectors_kept": int(keep.sum()),
    }
    return X[first[keep]], y[first[keep]], count[keep], h[first[keep]], stats


def cap_per_class(y: np.ndarray, h: np.ndarray, cap: int) -> np.ndarray:
    """Deterministic per-class cap by hash order (independent of row order and seed)."""
    keep = np.zeros(len(y), dtype=bool)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if len(idx) <= cap:
            keep[idx] = True
        else:
            keep[idx[np.argsort(h[idx])[:cap]]] = True
    return keep


def write_pool(path, X, feature_names, y, count, h, pool):
    df = pd.DataFrame(X.astype(np.float32), columns=feature_names)
    df["y"] = y.astype(np.int16)
    df["count"] = count.astype(np.int32)
    df["h"] = h.astype(np.uint64)
    df["pool"] = pool
    df.to_parquet(path, index=False, compression="zstd")
    return len(df)


def class_table(y, count, names):
    out = {}
    for k, name in enumerate(names):
        m = y == k
        out[name] = {"unique_vectors": int(m.sum()), "rows": int(count[m].sum())}
    return out


def save_meta(path, meta):
    with open(path, "w") as fh:
        json.dump(meta, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
