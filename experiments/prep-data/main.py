"""Leakage-aware preparation of the study datasets.

For each dataset: read raw files, drop rows with NaN/inf, drop identifier/shortcut features (documented
in DROP below with the reason), canonicalise and hash feature vectors, collapse exact duplicates
(keeping multiplicity), drop vectors with conflicting labels, cap very large classes deterministically
(by hash) to keep compute bounded, and write unique-vector parquet pools + meta.json.
"""
import gc
import glob
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import pandas as pd
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pyarrow as pa

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from common import log, out_dir, save_json  # noqa: E402
from prep_common import canonical_hash, cap_per_class, class_table, unique_vectors, write_pool  # noqa: E402

CFG = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prep_config.json")))


def find(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))


def finish(name, X, y, names, feats, pools, extra):
    """pools: dict pool_name -> boolean mask over rows (None = single pool 'all')."""
    od = out_dir(name)
    meta = {"dataset": name, "features": feats, "classes": names,
            "benign_index": names.index(CFG[name]["benign"]), "dropped_features": CFG[name]["drop"],
            "drop_reasons": CFG[name].get("drop_reasons", {}), "cap_unique_per_class": CFG[name]["cap"],
            "pools": {}, **extra}
    for pool, mask in pools.items():
        Xp, yp = X[mask], y[mask]
        Xu, yu, cu, hu, st = unique_vectors(Xp, yp)
        meta["pools"][pool] = {"dedup": st, "classes_before_cap": class_table(yu, cu, names)}
        keep = cap_per_class(yu, hu, CFG[name]["cap"])
        n = write_pool(os.path.join(od, f"{pool}.parquet"), Xu[keep], feats, yu[keep], cu[keep], hu[keep], pool)
        meta["pools"][pool]["written_unique_vectors"] = n
        log(name, pool, st)
    if len(pools) == 2 and "train" in pools and "test" in pools:
        # report test vectors that also occur in the train pool (they are removed from the test pool)
        pass
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=2, default=str)
    save_json(meta, "summaries", f"{name}.json")


# ----------------------------------------------------------------------------- CICIoT2023
def prep_ciciot2023():
    name = "ciciot2023"
    c = CFG[name]
    files = [f for f in find("part-*.csv") if "CICIoT2023" in f]
    log(name, "files", len(files))
    Xs, ys, label_map, feats = [], [], {}, None
    n_bad = 0
    for i, f in enumerate(files):
        df = pacsv.read_csv(f).to_pandas()
        lab = [col for col in df.columns if col.lower() == "label"][0]
        ylab = df.pop(lab).astype(str)
        df = df.drop(columns=[d for d in c["drop"] if d in df.columns])
        if feats is None:
            feats = list(df.columns)
        X = df[feats].to_numpy(np.float32)
        ok = np.isfinite(X).all(1)
        n_bad += int((~ok).sum())
        for v in ylab.unique():
            label_map.setdefault(v, None)
        Xs.append(X[ok])
        ys.append(ylab.to_numpy()[ok])
        if i % 40 == 0:
            log(f"  {i + 1}/{len(files)}")
        del df
        gc.collect()
    names = sorted(label_map)
    if c["benign"] in names:
        names.remove(c["benign"])
        names = [c["benign"]] + names
    lut = {n: i for i, n in enumerate(names)}
    X = np.concatenate(Xs)
    y = np.array([lut[v] for v in np.concatenate(ys)], dtype=np.int64)
    del Xs, ys
    gc.collect()
    finish(name, X, y, names, feats, {"all": np.ones(len(y), dtype=bool)}, {"rows_dropped_nonfinite": n_bad})


# ----------------------------------------------------------------------------- CICIoMT2024
def iomt_label(path):
    base = os.path.basename(path)
    base = re.sub(r"_(train|test)\.pcap\.csv$", "", base)
    return re.sub(r"\d+$", "", base)


def prep_ciciomt2024():
    name = "ciciomt2024"
    c = CFG[name]
    frames = []
    for split in ("train", "test"):
        for f in [f for f in find("*.pcap.csv") if f"/{split}/" in f and "WiF" in f]:
            df = pd.read_csv(f)
            df["__label"] = iomt_label(f)
            df["__pool"] = split
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    del frames
    feats = [col for col in df.columns if not col.startswith("__") and col not in c["drop"]]
    X = df[feats].to_numpy(np.float32)
    ok = np.isfinite(X).all(1)
    names = sorted(df["__label"].unique())
    names.remove(c["benign"])
    names = [c["benign"]] + names
    lut = {n: i for i, n in enumerate(names)}
    y = df["__label"].map(lut).to_numpy(np.int64)
    pool = df["__pool"].to_numpy()
    X, y, pool = X[ok], y[ok], pool[ok]
    # remove from the test pool every vector that also occurs in the train pool
    h = canonical_hash(X)
    in_train = np.isin(h, h[pool == "train"])
    overlap = (pool == "test") & in_train
    keep = ~overlap
    finish(name, X[keep], y[keep], names, feats,
           {"train": (pool == "train")[keep], "test": (pool == "test")[keep]},
           {"rows_dropped_nonfinite": int((~ok).sum()), "test_rows_removed_seen_in_train": int(overlap.sum())})


# ----------------------------------------------------------------------------- Edge-IIoTset (curated)
def prep_edgeiiotset():
    name = "edgeiiotset"
    c = CFG[name]
    path = find("edgeiiotset_scenarios_v1_ml_ready.parquet")[0]
    schema = pq.ParquetFile(path).schema_arrow
    str_cols = [f.name for f in schema if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
    df = pq.read_table(path, read_dictionary=str_cols).to_pandas()
    ycol = c["label_col"]
    ystr = df[ycol].astype(str)
    drop = [col for col in c["drop"] if col in df.columns] + [col for col in c.get("label_cols", []) if col in df.columns]
    df = df.drop(columns=drop)
    cat_maps = {}
    for col in list(df.columns):
        if df[col].dtype == object or str(df[col].dtype) == "category":
            cats = sorted(df[col].astype(str).unique())
            cat_maps[col] = cats[:200]
            df[col] = pd.Categorical(df[col].astype(str), categories=cats).codes.astype(np.float32)
    feats = list(df.columns)
    X = df.to_numpy(np.float32)
    ok = np.isfinite(X).all(1)
    names = sorted(ystr.unique())
    names.remove(c["benign"])
    names = [c["benign"]] + names
    lut = {n: i for i, n in enumerate(names)}
    y = ystr.map(lut).to_numpy(np.int64)
    finish(name, X[ok], y[ok], names, feats, {"all": ok[ok]},
           {"rows_dropped_nonfinite": int((~ok).sum()), "categorical_codes": cat_maps})


if __name__ == "__main__":
    for ds in CFG["run"]:
        try:
            {"ciciot2023": prep_ciciot2023, "ciciomt2024": prep_ciciomt2024,
             "edgeiiotset": prep_edgeiiotset}[ds]()
        except Exception:
            log(ds, "FAILED\n" + traceback.format_exc())
            save_json({"traceback": traceback.format_exc()}, "summaries", f"error_{ds}.json")
        gc.collect()
    log("done")
