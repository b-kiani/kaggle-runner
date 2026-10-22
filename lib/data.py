"""Load a prepared dataset and derive leakage-free splits from vector hashes and the seed.

Split assignment is a pure function of (vector hash, seed), so a vector is in exactly one split and
splits are reproducible. Per-class caps keep compute bounded; the same caps apply to every method.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

DEFAULT_CAPS = {"train": 30_000, "val": 5_000, "cal_a": 20_000, "cal_b": 20_000, "cal_b_src": 20_000,
                "test": 20_000}

# fraction boundaries for a single pool, and for official train/test pools
# cal_b and test get EQUAL fractions so that, with equal per-class caps, their class mixes match
# (cal_b must be exchangeable with test for the marginal risks).
SINGLE_POOL = {"train": (0.00, 0.50), "val": (0.50, 0.55), "cal_a": (0.55, 0.70),
               "cal_b": (0.70, 0.85), "test": (0.85, 1.00)}
TRAIN_POOL = {"train": (0.00, 0.75), "val": (0.75, 0.80), "cal_a": (0.80, 0.90), "cal_b_src": (0.90, 1.00)}
TEST_POOL = {"cal_b": (0.00, 0.50), "test": (0.50, 1.00)}


def _uniform(h: np.ndarray, seed: int) -> np.ndarray:
    """splitmix64(h xor seed-constant) mapped to [0, 1)."""
    x = (h.astype(np.uint64) ^ np.uint64((0x9E3779B97F4A7C15 * (seed + 1)) & 0xFFFFFFFFFFFFFFFF))
    with np.errstate(over="ignore"):
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def find_prep(dataset: str) -> str:
    hits = glob.glob(f"/kaggle/input/**/{dataset}/meta.json", recursive=True) + \
           glob.glob(f"prep_out/{dataset}/meta.json")
    if not hits:
        raise FileNotFoundError(f"prepared data for {dataset} not found")
    return os.path.dirname(hits[0])


def load(dataset: str, seed: int, caps: dict | None = None, root: str | None = None, pool_mode: str = "native"):
    """pool_mode='native' keeps the prepared pools (e.g. official train/test captures, temporal pools);
    pool_mode='merge' treats all pools as one vector-disjoint pool (vectors are already unique across pools)."""
    root = root or find_prep(dataset)
    meta = json.load(open(os.path.join(root, "meta.json")))
    feats = meta["features"]
    caps = {**DEFAULT_CAPS, **(caps or {})}
    parts = {}
    for f in sorted(glob.glob(os.path.join(root, "*.parquet"))):
        df = pd.read_parquet(f)
        pool = str(df["pool"].iloc[0]) if len(df) else "all"
        if pool_mode == "merge":
            pool = "all"
        scheme = SINGLE_POOL if pool == "all" else TRAIN_POOL if pool == "train" else TEST_POOL
        u = _uniform(df["h"].to_numpy(np.uint64), seed)
        for split, (lo, hi) in scheme.items():
            m = (u >= lo) & (u < hi)
            parts.setdefault(split, []).append((df.loc[m], u[m]))
    out = {"meta": meta, "features": feats, "classes": meta["classes"],
           "benign_index": meta["benign_index"], "seed": seed}
    for split, chunks in parts.items():
        df = pd.concat([c[0] for c in chunks], ignore_index=True)
        u = np.concatenate([c[1] for c in chunks])
        y = df["y"].to_numpy(np.int64)
        keep = np.zeros(len(df), dtype=bool)
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            idx = idx[np.argsort(u[idx])][: caps[split]]
            keep[idx] = True
        df = df.loc[keep]
        out[split] = {
            "X": df[feats].to_numpy(np.float32),
            "y": df["y"].to_numpy(np.int64),
            "count": df["count"].to_numpy(np.int64),
            "h": df["h"].to_numpy(np.uint64),
        }
    return out


def summary(d):
    s = {}
    for split in ("train", "val", "cal_a", "cal_b", "test"):
        if split in d:
            y = d[split]["y"]
            s[split] = {"n": int(len(y)), "classes_present": int(len(np.unique(y)))}
    return s
