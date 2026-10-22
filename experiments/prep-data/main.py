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
from prep_common import (canonical_hash, cap_per_class, class_table, dedup_index,  # noqa: E402
                         unique_vectors, write_pool)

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
    """Memory-lean path for 46.7M rows: hash per file, deduplicate on hashes, gather kept rows only."""
    name = "ciciot2023"
    c = CFG[name]
    files = [f for f in find("part-*.csv") if "CICIoT2023" in f]
    log(name, "files", len(files))
    Xs, ys, hs, label_codes, feats = [], [], [], {}, None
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
            label_codes.setdefault(v, len(label_codes))
        X = np.ascontiguousarray(X[ok])
        Xs.append(X)
        ys.append(ylab.map(label_codes).to_numpy(np.int16)[ok])
        hs.append(canonical_hash(X))
        if i % 40 == 0:
            log(f"  {i + 1}/{len(files)}")
        del df
        gc.collect()
    names = sorted(label_codes)
    names.remove(c["benign"])
    names = [c["benign"]] + names
    remap = np.zeros(len(label_codes), dtype=np.int64)
    for lab, code in label_codes.items():
        remap[code] = names.index(lab)
    y = remap[np.concatenate(ys)]
    h = np.concatenate(hs)
    offsets = np.cumsum([0] + [len(x) for x in Xs])
    del ys, hs
    first, count, st = dedup_index(h, y)
    yu, hu = y[first], h[first]
    log(name, "dedup", st)
    keep = cap_per_class(yu, hu, c["cap"])
    sel = first[keep]
    # gather the kept rows file by file
    fidx = np.searchsorted(offsets, sel, side="right") - 1
    Xu = np.empty((len(sel), len(feats)), dtype=np.float32)
    for fi in np.unique(fidx):
        m = fidx == fi
        Xu[m] = Xs[fi][sel[m] - offsets[fi]]
    od = out_dir(name)
    n = write_pool(os.path.join(od, "all.parquet"), Xu, feats, yu[keep], count[keep], hu[keep], "all")
    meta = {"dataset": name, "features": feats, "classes": names, "benign_index": 0,
            "dropped_features": c["drop"], "drop_reasons": c.get("drop_reasons", {}),
            "cap_unique_per_class": c["cap"], "rows_dropped_nonfinite": n_bad,
            "pools": {"all": {"dedup": st, "classes_before_cap": class_table(yu, count, names),
                              "written_unique_vectors": n}}}
    json.dump(meta, open(os.path.join(od, "meta.json"), "w"), indent=2, default=str)
    save_json(meta, "summaries", f"{name}.json")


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
    missing_tokens = set(c.get("missing_tokens", []))
    for col in list(df.columns):
        if df[col].dtype == object or str(df[col].dtype) == "category":
            s = df[col].astype(str).str.strip()
            # canonicalise the different spellings of 'absent' (a known capture-file artefact)
            s = s.where(~s.isin(missing_tokens), "__MISSING__")
            cats = sorted(s.unique())
            cat_maps[col] = {"n": len(cats), "values": cats[:60]}
            df[col] = pd.Categorical(s, categories=cats).codes.astype(np.float32)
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


# ----------------------------------------------------------------------------- CIC IIoT 2025 (DataSense)
def prep_ciciiot2025():
    """1-s device windows; technique-level labels (port variants merged); temporal protocol: within every
    scenario, the earliest 65% of windows form the 'train' pool and the latest 35% the 'test' pool;
    vectors of the test pool that also occur in the train pool are removed."""
    name = "ciciiot2025"
    c = CFG[name]
    files = [f for f in find("*_samples_1sec.csv")]
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    drop = set(c["drop"]) | {"label_full", "label1", "label2", "label3", "label4"}
    feats = [col for col in df.columns if col not in drop and pd.api.types.is_numeric_dtype(df[col])]
    non_numeric = [col for col in df.columns if col not in drop and col not in feats]
    X = df[feats].to_numpy(np.float32)
    ok = np.isfinite(X).all(1)
    tech = df["label3"].astype(str).str.replace(r"-port-\d+$", "", regex=True).to_numpy()
    names = sorted(set(tech[ok]))
    names.remove(c["benign"])
    names = [c["benign"]] + names
    lut = {n: i for i, n in enumerate(names)}
    y = np.array([lut[v] for v in tech[ok]], dtype=np.int64)
    scen = df["label_full"].astype(str).to_numpy()[ok]
    ts = pd.to_datetime(df["timestamp_start"], errors="coerce").astype("int64").to_numpy()[ok]
    X = X[ok]
    pool = np.empty(len(y), dtype=object)
    for s in np.unique(scen):
        ii = np.flatnonzero(scen == s)
        o = ii[np.argsort(ts[ii], kind="stable")]
        cut = int(np.ceil(c.get("train_fraction", 0.65) * len(o)))
        pool[o[:cut]] = "train"
        pool[o[cut:]] = "test"
    h = canonical_hash(X)
    overlap = (pool == "test") & np.isin(h, h[pool == "train"])
    keep = ~overlap
    finish(name, X[keep], y[keep], names, feats,
           {"train": (pool == "train")[keep], "test": (pool == "test")[keep]},
           {"rows_dropped_nonfinite": int((~ok).sum()), "test_rows_removed_seen_in_train": int(overlap.sum()),
            "non_numeric_dropped": non_numeric, "label_level": "technique (label3 with port suffix merged)",
            "split_protocol": "temporal within scenario: earliest 65% -> train pool, latest 35% -> test pool"})


if __name__ == "__main__":
    for ds in CFG["run"]:
        try:
            {"ciciot2023": prep_ciciot2023, "ciciomt2024": prep_ciciomt2024,
             "edgeiiotset": prep_edgeiiotset, "ciciiot2025": prep_ciciiot2025}[ds]()
        except Exception:
            log(ds, "FAILED\n" + traceback.format_exc())
            save_json({"traceback": traceback.format_exc()}, "summaries", f"error_{ds}.json")
        gc.collect()
    log("done")
