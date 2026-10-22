"""Viability check for the third dataset under the leakage-aware protocol.

A. CIC IIoT 2025 (DataSense), 1-s windows: drop identifiers/timestamps/list-valued fields, collapse
   duplicates, drop conflicted vectors; RF / XGBoost macro-F1 at the 8-category and fine-grained levels
   under (i) a vector-disjoint random split and (ii) a temporal split inside every scenario.
B. CIC IoT-DIAD 2024 flows: drop identifiers; capture-file-disjoint split per class; same models.
"""
import gc
import glob
import json
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
import xgboost as xgb  # noqa: E402

from common import log, save_json  # noqa: E402
from prep_common import canonical_hash, dedup_index  # noqa: E402

RNG = np.random.default_rng(0)


def find(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))


def fit_eval(Xtr, ytr, Xte, yte, names):
    out = {}
    from sklearn.utils.class_weight import compute_sample_weight
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, class_weight="balanced_subsample", random_state=0)
    rf.fit(Xtr, ytr)
    p = rf.predict(Xte)
    out["rf_macro_f1"] = float(f1_score(yte, p, average="macro"))
    out["rf_per_class_f1"] = dict(zip([names[k] for k in np.unique(yte)],
                                      f1_score(yte, p, average=None, labels=np.unique(yte)).round(4).tolist()))
    K = len(names)
    m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist", n_jobs=-1,
                          objective="multi:softprob", num_class=K, random_state=0)
    m.fit(Xtr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    p2 = m.predict(Xte)
    out["xgb_macro_f1"] = float(f1_score(yte, p2, average="macro"))
    if K <= 12:
        out["xgb_confusion"] = confusion_matrix(yte, p2, labels=np.arange(K)).tolist()
    out["n_train"], out["n_test"] = int(len(ytr)), int(len(yte))
    return out


def cap(y, per, rng=RNG):
    idx = []
    for c in np.unique(y):
        ii = np.flatnonzero(y == c)
        idx.append(rng.choice(ii, min(per, len(ii)), replace=False))
    return np.sort(np.concatenate(idx))


# ----------------------------------------------------------------------------- A. DataSense
def datasense():
    res = {}
    files = [f for f in find("*_samples_1sec.csv")]
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    log("DataSense rows", len(df))
    drop = {"device_name", "device_mac", "label_full", "label1", "label2", "label3", "label4",
            "timestamp", "timestamp_start", "timestamp_end"}
    feats = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
    res["features"] = feats
    res["dropped_non_numeric"] = [c for c in df.columns if c not in drop and c not in feats]
    X = df[feats].to_numpy(np.float32)
    ok = np.isfinite(X).all(1)
    ts = pd.to_datetime(df["timestamp_start"], errors="coerce").astype("int64").to_numpy()
    scen = df["label_full"].astype(str).to_numpy()
    for level in ("label2", "label3"):
        lab = df[level].astype(str).to_numpy()
        names = sorted(set(lab[ok]))
        names.remove("benign")
        names = ["benign"] + names
        lut = {n: i for i, n in enumerate(names)}
        y = np.array([lut[v] for v in lab[ok]])
        Xo, so, to = X[ok], scen[ok], ts[ok]
        h = canonical_hash(Xo)
        first, count, st = dedup_index(h, y)
        r = {"dedup": st, "n_classes": len(names)}
        Xu, yu, su, tu, hu = Xo[first], y[first], so[first], to[first], h[first]
        r["class_counts_unique"] = {names[k]: int((yu == k).sum()) for k in range(len(names))}
        # (i) vector-disjoint random split (70/30 by hash)
        te = (hu % 10) >= 7
        r["random_split"] = fit_eval(Xu[~te], yu[~te], Xu[te], yu[te], names)
        # (ii) temporal split inside each scenario: last 30% of each scenario's windows -> test
        te2 = np.zeros(len(yu), dtype=bool)
        for s in np.unique(su):
            ii = np.flatnonzero(su == s)
            o = ii[np.argsort(tu[ii])]
            te2[o[int(0.7 * len(o)):]] = True
        r["temporal_split"] = fit_eval(Xu[~te2], yu[~te2], Xu[te2], yu[te2], names)
        r["names"] = names
        res[level] = r
        log("DataSense", level, {k: (v["rf_macro_f1"], v["xgb_macro_f1"]) for k, v in r.items()
                                 if isinstance(v, dict) and "rf_macro_f1" in v})
        save_json(res, "candidates", "datasense.json")


# ----------------------------------------------------------------------------- B. CIC IoT-DIAD 2024 flows
def diad():
    files = [f for f in find("*.csv") if "DIAD" in f and "Flow" in os.path.basename(f)]
    log("DIAD flow files", len(files))
    ident = {"Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp", "Label"}
    Xs, ys, fs, ts = [], [], [], []
    names_set, feats = set(), None
    for i, f in enumerate(files):
        try:
            d = pd.read_csv(f, low_memory=False)
        except Exception as exc:
            log("skip", f, exc)
            continue
        lab = re.sub(r"\d*\.pcap_Flow\.csv$", "", os.path.basename(f))
        if feats is None:
            feats = [c for c in d.columns if c not in ident]
        X = d[feats].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        ok = np.isfinite(X).all(1)
        if ok.sum() > 150_000:  # cap rows per file for the viability check
            keep = np.flatnonzero(ok)
            keep = RNG.choice(keep, 150_000, replace=False)
            ok = np.zeros(len(ok), dtype=bool)
            ok[keep] = True
        Xs.append(X[ok])
        ys.append(np.array([lab] * int(ok.sum())))
        fs.append(np.array([i] * int(ok.sum())))
        tt = pd.to_datetime(d.get("Timestamp", pd.Series([None] * len(d))), errors="coerce", dayfirst=True)
        ts.append(tt.astype("int64").to_numpy()[ok])
        names_set.add(lab)
        if i % 20 == 0:
            log(f"  {i + 1}/{len(files)}")
        del d
        gc.collect()
    names = sorted(names_set)
    if "BenignTraffic" in names:
        names.remove("BenignTraffic")
        names = ["BenignTraffic"] + names
    lut = {n: i for i, n in enumerate(names)}
    X = np.concatenate(Xs)
    y = np.array([lut[v] for v in np.concatenate(ys)])
    fid = np.concatenate(fs)
    del Xs, ys
    h = canonical_hash(X)
    first, count, st = dedup_index(h, y)
    res = {"files": len(files), "features": feats, "names": names, "dedup": st}
    Xu, yu, fu, hu = X[first], y[first], fid[first], h[first]
    res["files_per_class"] = {names[k]: int(len(np.unique(fu[yu == k]))) for k in range(len(names))}
    res["class_counts_unique"] = {names[k]: int((yu == k).sum()) for k in range(len(names))}
    # capture-disjoint: for classes with >= 2 files, ~70% of files to train; single-file classes split by hash
    te = np.zeros(len(yu), dtype=bool)
    for k in range(len(names)):
        ii = np.flatnonzero(yu == k)
        fl = np.unique(fu[ii])
        if len(fl) >= 2:
            test_files = fl[int(np.ceil(0.7 * len(fl))):] if len(fl) > 2 else fl[1:]
            te[ii[np.isin(fu[ii], test_files)]] = True
        else:
            te[ii[(hu[ii] % 10) >= 7]] = True
    tr_i = cap(yu[~te], 30_000)
    te_i = cap(yu[te], 20_000)
    Xtr, ytr = Xu[~te][tr_i], yu[~te][tr_i]
    Xte, yte = Xu[te][te_i], yu[te][te_i]
    res["capture_disjoint"] = fit_eval(Xtr, ytr, Xte, yte, names)
    te_r = (hu % 10) >= 7
    tr_i = cap(yu[~te_r], 30_000)
    te_i = cap(yu[te_r], 20_000)
    res["random_vector_split"] = fit_eval(Xu[~te_r][tr_i], yu[~te_r][tr_i], Xu[te_r][te_i], yu[te_r][te_i], names)
    log("DIAD", res["capture_disjoint"]["rf_macro_f1"], res["random_vector_split"]["rf_macro_f1"])
    save_json(res, "candidates", "diad.json")


if __name__ == "__main__":
    for fn in (datasense, diad):
        try:
            fn()
        except Exception:
            log(fn.__name__, "FAILED", traceback.format_exc())
            save_json({"traceback": traceback.format_exc()}, "candidates", f"error_{fn.__name__}.json")
    log("done")
