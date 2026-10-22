"""Data audit for candidate IoT intrusion-detection datasets.

For each dataset: inventory, class counts, missing values, exact-duplicate and label-conflict
rates, train/test overlap where an official split exists, and a single-feature shortcut scan
(decision tree on one feature at a time, evaluated on vectors never seen in training).
Writes JSON summaries to /kaggle/working/audit/.
"""
import gc
import glob
import json
import os
import re
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

OUT = "/kaggle/working/audit" if os.path.isdir("/kaggle/working") else "audit_out"
os.makedirs(OUT, exist_ok=True)
RNG = np.random.default_rng(0)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save(name, obj):
    with open(os.path.join(OUT, f"{name}.json"), "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def find(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))


def row_hash(X: pd.DataFrame) -> np.ndarray:
    return pd.util.hash_pandas_object(X, index=False).to_numpy(dtype=np.uint64)


def dup_stats(h: np.ndarray, y: np.ndarray) -> dict:
    """Exact-duplicate rate on feature vectors and number of vectors carrying conflicting labels."""
    n = len(h)
    order = np.lexsort((y, h))
    hs, ys = h[order], y[order]
    new_vec = np.empty(n, dtype=bool)
    new_vec[0] = True
    new_vec[1:] = hs[1:] != hs[:-1]
    n_unique_vec = int(new_vec.sum())
    new_pair = new_vec.copy()
    new_pair[1:] |= ys[1:] != ys[:-1]
    n_unique_pair = int(new_pair.sum())
    # vectors whose rows carry >1 distinct label
    grp = np.cumsum(new_vec) - 1
    pair_per_vec = np.bincount(grp, weights=new_pair.astype(np.int64), minlength=n_unique_vec)
    conflicted_vecs = int((pair_per_vec > 1).sum())
    rows_in_conflicted = int(np.isin(grp, np.flatnonzero(pair_per_vec > 1)).sum())
    return {
        "rows": n,
        "unique_vectors": n_unique_vec,
        "unique_vector_label_pairs": n_unique_pair,
        "duplicate_row_rate": round(1 - n_unique_vec / n, 6),
        "conflicted_vectors": conflicted_vecs,
        "rows_in_conflicted_vectors": rows_in_conflicted,
    }


def per_class_unique(h, y, names):
    out = {}
    for k, name in enumerate(names):
        m = y == k
        if m.any():
            out[name] = {"rows": int(m.sum()), "unique_vectors": int(len(np.unique(h[m])))}
    return out


def shortcut_scan(Xtr, ytr, Xte, yte, feature_names, max_leaf_nodes=256, top=15):
    """Macro-F1 of a decision tree trained on ONE feature, for every feature."""
    res = []
    for j, f in enumerate(feature_names):
        try:
            dt = DecisionTreeClassifier(max_leaf_nodes=max_leaf_nodes, random_state=0)
            dt.fit(Xtr[:, [j]], ytr)
            p = dt.predict(Xte[:, [j]])
            res.append({"feature": f, "macro_f1": round(float(f1_score(yte, p, average="macro")), 4)})
        except Exception as exc:  # constant feature etc.
            res.append({"feature": f, "error": str(exc)[:200]})
    res.sort(key=lambda r: -r.get("macro_f1", -1))
    return res[: max(top, 0) or None]


def hgb_check(Xtr, ytr, Xte, yte, feature_names, drop=()):
    keep = [j for j, f in enumerate(feature_names) if f not in drop]
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=0)
    clf.fit(Xtr[:, keep], ytr)
    p = clf.predict(Xte[:, keep])
    return round(float(f1_score(yte, p, average="macro")), 4)


def disjoint_halves(h, X, y, n_max=400_000):
    """Split unique vectors into two halves by hash parity (no vector in both)."""
    _, first = np.unique(h, return_index=True)
    X, y, h = X[first], y[first], h[first]
    a = (h % 2) == 0
    ia, ib = np.flatnonzero(a), np.flatnonzero(~a)
    ia = RNG.choice(ia, min(n_max, len(ia)), replace=False)
    ib = RNG.choice(ib, min(n_max, len(ib)), replace=False)
    return X[ia], y[ia], X[ib], y[ib]


# ----------------------------------------------------------------------------- CICIoT2023
def audit_ciciot2023():
    files = [f for f in find("part-*.csv") if "CICIoT2023" in f]
    log("CICIoT2023 files:", len(files))
    label_map, hashes, labels, iat, samples = {}, [], [], [], []
    cols = None
    n_nan = n_inf = 0
    fstats = None
    for i, f in enumerate(files):
        tbl = pacsv.read_csv(f)
        df = tbl.to_pandas()
        lab_col = [c for c in df.columns if c.lower() == "label"][0]
        ylab = df.pop(lab_col).astype(str)
        X = df.astype(np.float32)
        if cols is None:
            cols = list(X.columns)
            fstats = {c: [np.inf, -np.inf] for c in cols}
        vals = X.to_numpy()
        n_nan += int(np.isnan(vals).sum())
        n_inf += int(np.isinf(vals).sum())
        for j, c in enumerate(cols):
            col = vals[:, j]
            col = col[np.isfinite(col)]
            if len(col):
                fstats[c][0] = min(fstats[c][0], float(col.min()))
                fstats[c][1] = max(fstats[c][1], float(col.max()))
        for v in ylab.unique():
            label_map.setdefault(v, len(label_map))
        y = ylab.map(label_map).to_numpy(np.int16)
        hashes.append(row_hash(X))
        labels.append(y)
        if "IAT" in X.columns:
            iat.append(X["IAT"].to_numpy(np.float32))
        take = RNG.random(len(X)) < 0.02
        samples.append((vals[take], y[take]))
        if i % 20 == 0:
            log(f"  file {i + 1}/{len(files)} rows so far {sum(len(h) for h in hashes):,}")
        del tbl, df, X, vals
        gc.collect()
    h = np.concatenate(hashes)
    y = np.concatenate(labels)
    names = [k for k, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    summary = {
        "files": len(files),
        "features": cols,
        "n_features": len(cols),
        "nan_values": n_nan,
        "inf_values": n_inf,
        "class_counts": {names[k]: int(c) for k, c in zip(*np.unique(y, return_counts=True))},
        "duplicates": dup_stats(h, y),
        "per_class": per_class_unique(h, y, names),
        "feature_min_max": fstats,
    }
    log("CICIoT2023 duplicates:", summary["duplicates"])
    if iat:
        a = np.concatenate(iat)
        q = {}
        for k, name in enumerate(names):
            m = y == k
            if m.any():
                q[name] = [float(x) for x in np.quantile(a[m], [0.01, 0.25, 0.5, 0.75, 0.99])]
        summary["iat_quantiles_by_class"] = q
        summary["iat_distinct_values"] = int(len(np.unique(a)))
    Xs = np.concatenate([s[0] for s in samples])
    ys = np.concatenate([s[1] for s in samples])
    Xs = np.nan_to_num(Xs, nan=0.0, posinf=0.0, neginf=0.0)
    hs = row_hash(pd.DataFrame(Xs))
    Xa, ya, Xb, yb = disjoint_halves(hs, Xs, ys)
    log("CICIoT2023 shortcut scan on", len(Xa), "/", len(Xb))
    summary["shortcut_scan_single_feature"] = shortcut_scan(Xa, ya, Xb, yb, cols, top=46)
    summary["hgb_all_features_macro_f1"] = hgb_check(Xa, ya, Xb, yb, cols)
    summary["hgb_without_IAT_macro_f1"] = hgb_check(Xa, ya, Xb, yb, cols, drop=("IAT",))
    summary["hgb_without_IAT_Number_Weight_macro_f1"] = hgb_check(
        Xa, ya, Xb, yb, cols, drop=("IAT", "Number", "Weight"))
    save("ciciot2023", summary)
    log("CICIoT2023 done")


# ----------------------------------------------------------------------------- CICIoMT2024
def iomt_label(path):
    base = os.path.basename(path)
    base = re.sub(r"_(train|test)\.pcap\.csv$", "", base)
    return re.sub(r"\d+$", "", base)


def audit_ciciomt2024():
    tr = [f for f in find("*.pcap.csv") if "/train/" in f and "WiF" in f]
    te = [f for f in find("*.pcap.csv") if "/test/" in f and "WiF" in f]
    log("CICIoMT2024 train files", len(tr), "test files", len(te))
    parts = {}
    for split, files in (("train", tr), ("test", te)):
        frames = []
        for f in files:
            df = pd.read_csv(f)
            df["__label"] = iomt_label(f)
            df["__file"] = os.path.basename(f)
            frames.append(df)
        parts[split] = pd.concat(frames, ignore_index=True)
    cols = [c for c in parts["train"].columns if not c.startswith("__")]
    names = sorted(parts["train"]["__label"].unique())
    lmap = {n: i for i, n in enumerate(names)}
    summary = {"features": cols, "n_features": len(cols), "classes": names}
    hs = {}
    for split in ("train", "test"):
        d = parts[split]
        X = d[cols].astype(np.float32)
        y = d["__label"].map(lmap).to_numpy(np.int16)
        h = row_hash(X)
        hs[split] = (h, y, X.to_numpy())
        summary[split] = {
            "rows": len(d),
            "files": int(d["__file"].nunique()),
            "class_counts": d["__label"].value_counts().to_dict(),
            "nan_values": int(X.isna().sum().sum()),
            "inf_values": int(np.isinf(X.to_numpy()).sum()),
            "duplicates": dup_stats(h, y),
        }
    htr, hte = hs["train"][0], hs["test"][0]
    in_train = np.isin(hte, htr)
    summary["test_rows_with_vector_seen_in_train"] = int(in_train.sum())
    summary["test_rows_with_vector_seen_in_train_rate"] = round(float(in_train.mean()), 6)
    Xa, ya = hs["train"][2], hs["train"][1]
    Xb, yb = hs["test"][2], hs["test"][1]
    _, ia = np.unique(htr, return_index=True)
    keep_b = ~in_train
    _, ib = np.unique(hte[keep_b], return_index=True)
    Xa, ya = np.nan_to_num(Xa[ia]), ya[ia]
    Xb, yb = np.nan_to_num(Xb[keep_b][ib]), yb[keep_b][ib]
    sa = RNG.choice(len(Xa), min(400_000, len(Xa)), replace=False)
    sb = RNG.choice(len(Xb), min(400_000, len(Xb)), replace=False)
    log("CICIoMT2024 shortcut scan on", len(sa), "/", len(sb))
    summary["shortcut_scan_single_feature"] = shortcut_scan(Xa[sa], ya[sa], Xb[sb], yb[sb], cols, top=45)
    summary["hgb_official_split_unique_unseen_macro_f1"] = hgb_check(Xa[sa], ya[sa], Xb[sb], yb[sb], cols)
    if "IAT" in cols:
        summary["hgb_without_IAT_macro_f1"] = hgb_check(Xa[sa], ya[sa], Xb[sb], yb[sb], cols, drop=("IAT",))
    save("ciciomt2024", summary)
    log("CICIoMT2024 done")


# ----------------------------------------------------------------------------- Edge-IIoTset (curated)
def audit_edgeiiot():
    ml = find("edgeiiotset_scenarios_v1_ml_ready.parquet")
    meta = find("edgeiiotset_scenarios_v1_with_metadata.parquet")
    docs = {}
    for name in ("README.md", "SOURCE_AUDIT.md", "VERSION.md"):
        p = [f for f in find(name) if "edgeiiot" in f.lower()]
        if p:
            docs[name] = open(p[0]).read()
    summary = {"docs": docs}
    if ml:
        schema = pq.ParquetFile(ml[0]).schema_arrow
        str_cols = [f.name for f in schema if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
        tbl = pq.read_table(ml[0], read_dictionary=str_cols)
        df = tbl.to_pandas()
        summary["ml_ready_rows"] = len(df)
        summary["ml_ready_columns"] = {c: str(t) for c, t in df.dtypes.items()}
        lab = [c for c in df.columns if c.lower() in ("attack_type", "attack_label", "label")]
        summary["label_columns"] = lab
        for c in lab:
            summary[f"counts_{c}"] = df[c].value_counts().to_dict()
        obj = [c for c in df.columns
               if (df[c].dtype == object or str(df[c].dtype) == "category") and c not in lab]
        summary["string_columns_cardinality"] = {c: int(df[c].nunique()) for c in obj}
        ycol = "Attack_type" if "Attack_type" in df.columns else lab[0]
        ystr = df[ycol].astype(str)
        names = sorted(ystr.unique())
        y = ystr.map({n: i for i, n in enumerate(names)}).to_numpy(np.int16)
        Xdf = df.drop(columns=lab)
        for c in obj:
            Xdf[c] = Xdf[c].astype("category").cat.codes
        X = Xdf.astype(np.float32)
        h = row_hash(X)
        summary["duplicates"] = dup_stats(h, y)
        feats = list(X.columns)
        Xa, ya, Xb, yb = disjoint_halves(h, X.to_numpy(), y)
        log("Edge-IIoTset shortcut scan on", len(Xa), "/", len(Xb))
        summary["shortcut_scan_single_feature"] = shortcut_scan(Xa, ya, Xb, yb, feats, top=48)
        summary["hgb_all_features_macro_f1"] = hgb_check(Xa, ya, Xb, yb, feats)
        drop = tuple(f for f in feats if f in ("tcp.seq", "tcp.ack", "tcp.checksum", "tcp.ack_raw"))
        summary["dropped_for_check"] = drop
        if drop:
            summary["hgb_without_seq_ack_macro_f1"] = hgb_check(Xa, ya, Xb, yb, feats, drop=drop)
        del df, Xdf, X, tbl
        gc.collect()
    if meta:
        pf = pq.ParquetFile(meta[0])
        names = pf.schema_arrow.names
        summary["with_metadata_columns"] = names
        src = [c for c in names if c.startswith("source_")]
        if src:
            t = pq.read_table(meta[0], columns=src, read_dictionary=src).to_pandas()
            summary["source_columns_cardinality"] = {c: int(t[c].nunique()) for c in src}
            summary["source_examples"] = {c: t[c].drop_duplicates().head(30).astype(str).tolist() for c in src}
    save("edgeiiotset", summary)
    log("Edge-IIoTset done")


# ----------------------------------------------------------------------------- DataSense (CIC IIoT 2025)
def audit_datasense():
    files = [f for f in find("*_samples_*sec.csv")]
    summary = {"files": [(os.path.basename(f), os.path.getsize(f)) for f in files]}
    for w in ("1sec", "5sec", "10sec"):
        sel = [f for f in files if f.endswith(f"_{w}.csv")]
        if not sel:
            continue
        frames = [pd.read_csv(f, low_memory=False) for f in sel]
        df = pd.concat(frames, ignore_index=True)
        info = {"rows": len(df), "columns": {c: str(t) for c, t in df.dtypes.items()}}
        lab = [c for c in df.columns if "label" in c.lower() or "attack" in c.lower() or "class" in c.lower()]
        info["label_like_columns"] = lab
        for c in lab:
            vc = df[c].value_counts()
            info[f"counts_{c}"] = vc.head(80).to_dict()
            info[f"n_unique_{c}"] = int(len(vc))
        info["example_row"] = df.iloc[len(df) // 2].astype(str).to_dict()
        num = df.select_dtypes("number")
        info["n_numeric"] = num.shape[1]
        info["nan_values"] = int(df.isna().sum().sum())
        if lab:
            y = df[lab[-1]].astype(str)
            names = sorted(y.unique())
            yi = y.map({n: i for i, n in enumerate(names)}).to_numpy(np.int16)
            info["duplicates_numeric"] = dup_stats(row_hash(num.fillna(0).astype(np.float32)), yi)
        summary[w] = info
        del df, frames
        gc.collect()
    save("datasense", summary)
    log("DataSense done")


# ----------------------------------------------------------------------------- CIC IoT-DIAD 2024
def audit_diad():
    files = [f for f in find("*.csv") if "diad" in f.lower() or "DIAD" in f]
    summary = {"n_files": len(files), "files_sample": [f.replace("/kaggle/input/", "") for f in files[:200]]}
    sizes = {}
    for f in files:
        sizes[f.replace("/kaggle/input/", "")] = os.path.getsize(f)
    summary["total_bytes"] = sum(sizes.values())
    flow = [f for f in files if "flow" in f.lower()]
    if flow:
        head = pd.read_csv(flow[0], nrows=5)
        summary["flow_columns"] = list(head.columns)
    pkt = [f for f in files if "packet" in f.lower()]
    if pkt:
        head = pd.read_csv(pkt[0], nrows=5)
        summary["packet_columns"] = list(head.columns)
    save("iot_diad_2024", summary)
    log("IoT-DIAD done")


if __name__ == "__main__":
    import platform
    env = {"python": platform.python_version(), "cpus": os.cpu_count()}
    try:
        import psutil
        env["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    env["input_dirs"] = sorted(os.listdir("/kaggle/input")) if os.path.isdir("/kaggle/input") else []
    save("environment", env)
    log("environment", env)
    for fn in (audit_ciciomt2024, audit_edgeiiot, audit_datasense, audit_diad, audit_ciciot2023):
        try:
            fn()
        except Exception:
            err = traceback.format_exc()
            log(f"{fn.__name__} FAILED\n{err}")
            save(f"error_{fn.__name__}", {"traceback": err})
        gc.collect()
    log("all done")
