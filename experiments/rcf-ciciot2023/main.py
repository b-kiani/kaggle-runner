"""Revision 2: CERTA with label-conflicting feature vectors KEPT (one CPU kernel per dataset).

The main protocol removes every feature vector that carries more than one label. This run keeps them:
  removed    control: conflicting vectors dropped, as in the main protocol, prepared by the code below
  majority   kept, one vector each, with the label most of its raw rows carry (ties: smallest class index)
  class      kept, one vector each, in an additional class "conflict"
For every mode the reference expert, the screener, the certified exit sets and the specialists are trained and certified
from scratch with the settings of the main study (templates/gstage, unchanged), five seeds. The leaf-level export
(leaves.npz) also holds, for every calibration-B / test vector, how many raw rows carry it with which label, and for the
temporal dataset the later-period rows whose vector already occurs in the training period, so that the certificate can
be evaluated on raw rows with their own labels (analysis/revision2.py).
"""
import gc
import glob
import json
import os
import pickle
import re
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("out")
os.makedirs(WORK, exist_ok=True)

from setup_env import ensure  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import log, save_json  # noqa: E402
from prep_common import canonical_hash, cap_per_class, save_meta, write_pool  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "rconflict_config.json")))
DS = CFG["dataset"]


def find(pattern):
    return sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)) or sorted(glob.glob(f"input/**/{pattern}", recursive=True))


def dedup_keep(h, y):
    """Unique vectors with ALL labels: first row index, multiplicity, majority label, conflict flag, and the
    (vector, label, rows) table."""
    order = np.lexsort((y, h))
    hs, ys = h[order], y[order]
    new_vec = np.ones(len(h), dtype=bool)
    new_vec[1:] = hs[1:] != hs[:-1]
    vec = np.cumsum(new_vec) - 1
    new_pair = new_vec.copy()
    new_pair[1:] |= ys[1:] != ys[:-1]
    pid = np.cumsum(new_pair) - 1
    pn = np.bincount(pid).astype(np.int64)
    pv, pl = vec[new_pair], ys[new_pair]
    nv = int(vec[-1]) + 1
    count = np.bincount(vec, minlength=nv).astype(np.int64)
    nlab = np.bincount(pv, minlength=nv)
    # majority label: sort pairs by (vector, -rows, label), take the first of each vector
    o = np.lexsort((pl, -pn, pv))
    f = np.ones(len(o), dtype=bool)
    f[1:] = pv[o][1:] != pv[o][:-1]
    maj = pl[o][f]
    first = order[new_vec]
    st = {"rows": int(len(h)), "unique_vectors": nv, "conflicting_vectors": int((nlab > 1).sum()),
          "rows_in_conflicting_vectors": int(count[nlab > 1].sum()),
          "rows_not_carrying_the_majority_label": int(len(h) - np.bincount(pv, weights=pn * (pl == maj[pv]), minlength=nv).sum())}
    return first, count, maj, nlab > 1, (pv, pl, pn), st


def load_raw():
    """-> feature getter, labels, row pools, class names, feature names (same reading code as the prep kernels)"""
    if DS == "ciciot2023":
        import pyarrow.csv as pacsv
        files = [f for f in find("part-*.csv") if "CICIoT2023" in f] or find("part-*.csv")
        Xs, ys, codes, feats = [], [], {}, None
        for i, f in enumerate(files):
            df = pacsv.read_csv(f).to_pandas()
            lab = [c for c in df.columns if c.lower() == "label"][0]
            yl = df.pop(lab).astype(str)
            df = df.drop(columns=[c for c in CFG["drop"] if c in df.columns])
            feats = feats or list(df.columns)
            X = df[feats].to_numpy(np.float32)
            ok = np.isfinite(X).all(1)
            for v in yl.unique():
                codes.setdefault(v, len(codes))
            Xs.append(np.ascontiguousarray(X[ok]))
            ys.append(yl.map(codes).to_numpy(np.int16)[ok])
            if i % 40 == 0:
                log("file", i + 1, "/", len(files))
            del df, X
            gc.collect()
        names = sorted(codes)
        names.remove(CFG["benign"])
        names = [CFG["benign"]] + names
        remap = np.zeros(len(codes), dtype=np.int64)
        for v, c in codes.items():
            remap[c] = names.index(v)
        off = np.cumsum([0] + [len(x) for x in Xs])
        h = np.concatenate([canonical_hash(x) for x in Xs])

        def take(idx):
            fi = np.searchsorted(off, idx, side="right") - 1
            out = np.empty((len(idx), len(feats)), dtype=np.float32)
            for k in np.unique(fi):
                m = fi == k
                out[m] = Xs[k][idx[m] - off[k]]
            return out
        return take, remap[np.concatenate(ys)], h, np.full(off[-1], "all"), names, feats
    if DS == "ciciomt2024":
        frames = []
        for split in ("train", "test"):
            for f in [f for f in find("*.pcap.csv") if f"/{split}/" in f and "WiF" in f]:
                df = pd.read_csv(f)
                b = re.sub(r"_(train|test)\.pcap\.csv$", "", os.path.basename(f))
                df["__label"] = re.sub(r"\d+$", "", b)
                frames.append(df)
        df = pd.concat(frames, ignore_index=True)
        del frames
        feats = [c for c in df.columns if not c.startswith("__") and c not in CFG["drop"]]
        X = df[feats].to_numpy(np.float32)
        lab = df["__label"].to_numpy()
        pool = np.full(len(X), "all")
    else:
        df = pd.concat([pd.read_csv(f, low_memory=False) for f in find("*_samples_1sec.csv")], ignore_index=True)
        drop = set(CFG["drop"]) | {"label_full", "label1", "label2", "label3", "label4"}
        feats = [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]
        X = df[feats].to_numpy(np.float32)
        lab = df["label3"].astype(str).str.replace(r"-port-\d+$", "", regex=True).to_numpy()
        pool = None
    ok = np.isfinite(X).all(1)
    names = sorted(set(lab[ok]))
    names.remove(CFG["benign"])
    names = [CFG["benign"]] + names
    lut = {n: i for i, n in enumerate(names)}
    y = np.array([lut[v] for v in lab[ok]], dtype=np.int64)
    if pool is None:                       # temporal pools, as in prep-ciciiot2025
        scen = df["label_full"].astype(str).to_numpy()[ok]
        ts = pd.to_datetime(df["timestamp_start"], errors="coerce").astype("int64").to_numpy()[ok]
        pool = np.empty(len(y), dtype=object)
        for s in np.unique(scen):
            ii = np.flatnonzero(scen == s)
            o = ii[np.argsort(ts[ii], kind="stable")]
            cut = int(np.ceil(0.65 * len(o)))
            pool[o[:cut]], pool[o[cut:]] = "train", "test"
    else:
        pool = pool[ok]
    X = X[ok]
    return (lambda idx: X[idx]), y, canonical_hash(X), pool, names, feats


def prep():
    """write one prepared dataset per mode; return the row tables needed for the raw-row evaluation"""
    take, y, h, pool, names, feats = load_raw()
    log("raw rows", len(y), "classes", len(names), "features", len(feats))
    seen = np.isin(h, h[pool == "train"]) & (pool == "test") if (pool == "train").any() else np.zeros(len(y), dtype=bool)
    K = len(names)
    rows, stats, overlap = {}, {}, None
    writers = {m: {} for m in CFG["modes"]}
    for p in sorted(set(pool)):
        ii = np.flatnonzero((pool == p) & ~seen)
        first, count, maj, conf, (pv, pl, pn), st = dedup_keep(h[ii], y[ii])
        stats[p] = st
        first = ii[first]
        hu = h[first]
        rows[p] = {"h": hu[pv], "label": pl, "n": pn}
        log("pool", p, st)
        if conf.any():                    # what the conflicting vectors look like
            top = np.flatnonzero(conf)[np.argsort(-count[conf])[:8]]
            Xt = take(first[top])
            st["largest_conflicting_vectors"] = [
                {"rows": int(count[v]), "nonzero_features": int((Xt[i] != 0).sum()),
                 "labels": {names[a]: int(b) for a, b in sorted(zip(pl[pv == v], pn[pv == v]), key=lambda t: -t[1])[:6]},
                 "n_labels": int((pv == v).sum())} for i, v in enumerate(top)]
        for mode in CFG["modes"]:
            yy, keep = maj.copy(), np.ones(len(maj), dtype=bool)
            if mode == "removed":
                keep = ~conf
            elif mode == "class":
                yy = np.where(conf, K, maj)
            keep = np.flatnonzero(keep)
            keep = keep[cap_per_class(yy[keep], hu[keep], CFG["cap"])]
            nm = names + (["conflict"] if mode == "class" else [])
            od = os.path.join(WORK, f"{DS}-{mode}")
            os.makedirs(od, exist_ok=True)
            n = write_pool(os.path.join(od, f"{p}.parquet"), take(first[keep]), feats, yy[keep], count[keep], hu[keep], p)
            writers[mode][p] = {"written_unique_vectors": n, "conflicting_kept": int(conf[keep].sum())}
            meta = {"dataset": f"{DS}-{mode}", "features": feats, "classes": nm, "benign_index": 0, "pools": writers[mode]}
            save_meta(os.path.join(od, "meta.json"), meta)
        rows[p]["conf_h"] = hu[conf]
        gc.collect()
    if seen.any():
        ii = np.flatnonzero(seen)
        first, count, maj, conf, (pv, pl, pn), st = dedup_keep(h[ii], y[ii])
        stats["later_rows_seen_in_training_period"] = st
        overlap = {"X": take(ii[first]), "h": h[ii[first]], "vec": pv, "label": pl, "n": pn}
        log("later-period rows whose vector occurs in the training period", st)
    save_json({"stats": stats, "written": writers, "classes": names}, "conflict_stats.json")
    return rows, overlap, names


def run_stage(cfg):
    with open(os.path.join(HERE, "gstage_config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
    r = subprocess.run([sys.executable, os.path.join(HERE, "g_main.py")], cwd=WORK)
    log("g_main exit code", r.returncode)


def export(mode, seed, rows, overlap):
    import data as D
    import models as M  # noqa: F401  (needed to unpickle)
    import ours as O
    from leaf_export import export_leaves
    ds = f"{DS}-{mode}"
    d = D.load(ds, seed, CFG["gstage"].get("caps"), root=os.path.join(WORK, ds), pool_mode="native")
    base = os.path.join(WORK, ds, f"seed{seed}")
    rp = np.load(os.path.join(base, "ours", "ref_preds.npz"))
    art = {"yhat": {k: rp[k].astype(np.int64) for k in rp.files}, "tree": O.load(os.path.join(base, "ours", "screener.pkl")),
           "routers": {}, "specs": {}}
    for key in ("certified", "certified_secure"):
        art["routers"][key] = O.load(os.path.join(base, "ours", f"router_{key}.pkl"))
        art["specs"][key] = O.load(os.path.join(base, "ours", f"spec_{key}.pkl"))
    extra = {}
    pk = "all" if "all" in rows else "test"
    rh, rl, rn = rows[pk]["h"], rows[pk]["label"], rows[pk]["n"]
    ch = rows[pk]["conf_h"]
    o = np.argsort(rh, kind="stable")
    rh, rl, rn = rh[o], rl[o], rn[o]
    for sp in ("cal_b", "test"):
        hs = d[sp]["h"]
        extra[f"conf_{sp}"] = np.isin(hs, ch)
        a, b = np.searchsorted(rh, hs, "left"), np.searchsorted(rh, hs, "right")
        m = b - a
        flow = np.repeat(np.arange(len(hs)), m)
        pos = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m) + np.repeat(a, m)
        extra[f"rowflow_{sp}"], extra[f"rowlabel_{sp}"], extra[f"rown_{sp}"] = (
            flow.astype(np.int32), rl[pos].astype(np.int16), rn[pos].astype(np.int32))
    if overlap is not None and mode != "removed":
        with open(os.path.join(base, "models", "XGBvec.pkl"), "rb") as f:
            ref = pickle.load(f)
        X = overlap["X"]
        extra.update({"ov_leaf": art["tree"].apply(X).astype(np.int32), "ov_ref": np.asarray(ref.predict(X)).astype(np.int16),
                      "ov_spec": art["specs"]["certified"].predict(X).astype(np.int16), "ov_rowflow": overlap["vec"].astype(np.int32),
                      "ov_rowlabel": overlap["label"].astype(np.int16), "ov_rown": overlap["n"].astype(np.int32)})
    export_leaves(d, art, os.path.join(base, "leaves.npz"), extra)


if __name__ == "__main__":
    link = os.path.join(WORK, "prep_out")
    if not os.path.exists(link):
        os.symlink(WORK, link)
    try:
        ensure(["threadpoolctl", "xgboost"])
        rows, overlap, names = prep()
        gc.collect()
        for mode in CFG["modes"]:
            run_stage({**CFG["gstage"], "dataset": f"{DS}-{mode}"})
            for seed in CFG["gstage"]["seeds"]:
                try:
                    export(mode, seed, rows, overlap)
                    log("exported", mode, seed)
                except Exception:
                    log("export", mode, seed, "FAILED", traceback.format_exc()[-2500:])
    except Exception:
        log("FAILED", traceback.format_exc())
    try:
        os.unlink(link)
    except OSError:
        pass
    log("done")
