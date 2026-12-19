"""Stage RP (CPU kernel): how much of the gap to published accuracies comes from the protocol (Table 14).

For each dataset, on a fixed random sample of RAW rows (before de-duplication), the reference-expert configuration
is trained and tested under progressively stricter protocols:
  P1 raw rows, stratified random row split, all numeric features (incl. IAT)
  P2 as P1 without the capture-artefact / identifier features removed in the paper (IAT)
  P3 raw rows without IAT, split by feature vector (duplicates stay on one side), conflicting vectors removed;
     test weighted by multiplicity = natural traffic
  P4 unique vectors only (de-duplicated, conflicts removed), vector-disjoint split = the paper's protocol
Each protocol: 70 % train (10 % of it for early stopping), 30 % test. Outputs: /kaggle/working/rp_results.json
"""
import glob
import json
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
from setup_env import ensure  # noqa: E402
PKG_VERSIONS = ensure(["xgboost"])

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from common import environment, log, save_json  # noqa: E402
from prep_common import canonical_hash  # noqa: E402
import models as M  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "rproto_config.json")))
M.set_weighting("none")


def raw_ciciot2023(n, rng):
    files = sorted(f for f in glob.glob("/kaggle/input/**/part-*.csv", recursive=True) if "CICIoT2023" in f)
    take = rng.choice(len(files), min(CFG["ciciot2023_files"], len(files)), replace=False)
    df = pd.concat([pd.read_csv(files[i]) for i in take], ignore_index=True)
    lab = [c for c in df.columns if c.lower() == "label"][0]
    y = df.pop(lab).astype(str)
    return df, y


def raw_ciciomt2024(n, rng):
    frames = []
    for f in glob.glob("/kaggle/input/**/*.pcap.csv", recursive=True):
        if "WiF" not in f:
            continue
        base = re.sub(r"_(train|test)\.pcap\.csv$", "", os.path.basename(f))
        df = pd.read_csv(f)
        df["__y"] = re.sub(r"\d+$", "", base)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    y = df.pop("__y")
    return df, y


def raw_ciciiot2025(n, rng):
    files = sorted(glob.glob("/kaggle/input/**/*_samples_1sec.csv", recursive=True))
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    y = df["label3"].astype(str).str.replace(r"-port-\d+$", "", regex=True)
    drop = set(CFG["iiot_drop"]) | {"label_full", "label1", "label2", "label3", "label4"}
    df = df[[c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]]
    return df, y


def fit_eval(Xtr, ytr, Xte, yte, wte, K, kw, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(ytr))
    nv = max(1, int(0.1 * len(idx)))
    va, tr = idx[:nv], idx[nv:]
    m = M.XGB(multi_strategy="multi_output_tree", **kw)
    m.fit(Xtr[tr], ytr[tr], Xtr[va], ytr[va], K, seed=seed)
    p = m.predict(Xte)
    return {"accuracy": float(accuracy_score(yte, p, sample_weight=wte)),
            "macro_f1": float(f1_score(yte, p, average="macro", sample_weight=wte)),
            "n_train": int(len(ytr)), "n_test": int(len(yte)), "best_iteration": int(m.m.best_iteration)}


def run(ds, loader):
    rng = np.random.default_rng(0)
    t0 = time.time()
    df, ystr = loader(CFG["rows"], rng)
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    df = df[num].astype(np.float32)
    ok = np.isfinite(df.to_numpy()).all(1)
    df, ystr = df[ok].reset_index(drop=True), ystr[ok].reset_index(drop=True)
    if len(df) > CFG["rows"]:
        keep = np.sort(rng.choice(len(df), CFG["rows"], replace=False))
        df, ystr = df.iloc[keep].reset_index(drop=True), ystr.iloc[keep].reset_index(drop=True)
    names = sorted(ystr.unique())
    y = ystr.map({n: i for i, n in enumerate(names)}).to_numpy(np.int64)
    K = len(names)
    leak = [c for c in CFG["leak"].get(ds, []) if c in df.columns]
    kw = CFG["expert_kwargs"][ds]
    res = {"rows": int(len(df)), "classes": K, "leak_features": leak, "protocols": {}}
    log(ds, "rows", len(df), "loaded in", f"{time.time() - t0:.0f}s")
    X_all = df.to_numpy(np.float32)
    X_nl = df.drop(columns=leak).to_numpy(np.float32)
    # P1 / P2: stratified random row split
    te = np.zeros(len(y), dtype=bool)
    for k in np.unique(y):
        ii = np.flatnonzero(y == k)
        te[rng.choice(ii, int(round(0.3 * len(ii))), replace=False)] = True
    res["protocols"]["P1_raw_rows_all_features"] = fit_eval(X_all[~te], y[~te], X_all[te], y[te], None, K, kw)
    log(ds, "P1", res["protocols"]["P1_raw_rows_all_features"])
    res["protocols"]["P2_raw_rows_no_leak"] = fit_eval(X_nl[~te], y[~te], X_nl[te], y[te], None, K, kw)
    log(ds, "P2", res["protocols"]["P2_raw_rows_no_leak"])
    # vector identities on the leak-free features
    h = canonical_hash(X_nl)
    hu, inv = np.unique(h, return_inverse=True)
    nlab = pd.Series(y).groupby(inv).nunique().to_numpy()
    conflicted = nlab[inv] > 1
    res["duplicate_row_rate"] = float(1 - len(hu) / len(h))
    res["rows_in_conflicted_vectors"] = float(conflicted.mean())
    u = np.random.default_rng(1).random(len(hu))
    te_v = u[inv] < 0.3
    keep = ~conflicted
    # P3: raw rows, vector-disjoint, test weighted by multiplicity (rows kept as they are = natural mix)
    res["protocols"]["P3_vector_disjoint_rows"] = fit_eval(X_nl[keep & ~te_v], y[keep & ~te_v], X_nl[keep & te_v], y[keep & te_v], None, K, kw)
    log(ds, "P3", res["protocols"]["P3_vector_disjoint_rows"])
    # P4: unique vectors only (the paper's protocol, without per-class caps)
    first = np.unique(inv, return_index=True)[1]
    first = first[keep[first]]
    tv = te_v[first]
    res["protocols"]["P4_unique_vector_disjoint"] = fit_eval(X_nl[first[~tv]], y[first[~tv]], X_nl[first[tv]], y[first[tv]], None, K, kw)
    log(ds, "P4", res["protocols"]["P4_unique_vector_disjoint"])
    return res


if __name__ == "__main__":
    out = {"environment": environment(), "config": CFG}
    for ds, loader in (("ciciot2023", raw_ciciot2023), ("ciciomt2024", raw_ciciomt2024), ("ciciiot2025", raw_ciciiot2025)):
        if ds not in CFG["datasets"]:
            continue
        try:
            out[ds] = run(ds, loader)
        except Exception:
            out[ds] = {"error": traceback.format_exc()}
            log(ds, "FAILED", traceback.format_exc()[-2000:])
        save_json(out, "rp_results.json")
    log("done")
