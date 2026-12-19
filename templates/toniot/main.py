"""ToN-IoT (network) end to end, in one GPU kernel (revision, Table 17): the dataset from outside the CIC ecosystem.

  1. prep   : download the TON_IoT train_test_network data (UNSW; Hugging Face mirror codymlewis/TON_IoT_network),
              remove identifiers (addresses, ports, timestamp) and free-text fields, encode the remaining categorical
              Zeek fields as codes, merge duplicates (with multiplicities), drop vectors with conflicting labels,
              write prep_out/toniot/{all.parquet, meta.json} in the format of the other prep kernels.
  2. stage G: the GPU baselines, the reference expert, the distilled screener, the certified exit sets and the
              specialists (templates/gstage, unchanged), five seeds.
  3. stage C: CPU baselines, single-thread timing of every method, CERTA analyses and re-split validation
              (templates/cstage, unchanged), five seeds.
Outputs: /kaggle/working/toniot/seed<k>/{g_results.json, c_results.json, ours.json, ...}
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.abspath("out")
os.makedirs(WORK, exist_ok=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import log, save_json  # noqa: E402
from prep_common import class_table, save_meta, unique_vectors, write_pool  # noqa: E402

CFG = json.load(open(os.path.join(HERE, "toniot_config.json")))
ID_COLS = ["ts", "src_ip", "src_port", "dst_ip", "dst_port", "label"]
TEXT_COLS = ["dns_query", "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent", "http_orig_mime_types",
             "http_resp_mime_types", "weird_name", "weird_addl"]


def fetch_raw():
    local = sorted(glob.glob("/kaggle/input/**/*train_test_network*.csv", recursive=True))
    if local:
        return pd.concat([pd.read_csv(f, low_memory=False) for f in local], ignore_index=True), local
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"], check=False)
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=CFG.get("hf_repo", "codymlewis/TON_IoT_network"), repo_type="dataset")
    files = sorted(glob.glob(os.path.join(path, "**", "*.csv"), recursive=True) +
                   glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True))
    frames = [pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f, low_memory=False) for f in files]
    return pd.concat(frames, ignore_index=True), files


def prep():
    df, files = fetch_raw()
    log("toniot raw rows", len(df), "columns", list(df.columns))
    ycol = "type" if "type" in df.columns else [c for c in df.columns if c.lower() == "type"][0]
    ystr = df.pop(ycol).astype(str).str.strip().str.lower()
    df = df.drop(columns=[c for c in ID_COLS + TEXT_COLS if c in df.columns])
    cat_maps = {}
    for c in list(df.columns):
        if pd.api.types.is_bool_dtype(df[c]):
            df[c] = df[c].astype(np.float32)
        elif not pd.api.types.is_numeric_dtype(df[c]):
            s = df[c].astype(str).str.strip()
            num = pd.to_numeric(s.replace({"-": None, "": None}), errors="coerce")
            if num.notna().mean() >= 0.99 * (s.replace({"-": None, "": None}).notna().mean()) and num.notna().any():
                df[c] = num.fillna(-1).astype(np.float32)        # numeric field with '-' for absent
            else:
                cats = sorted(s.unique())
                cat_maps[c] = {"n": len(cats), "values": cats[:40]}
                df[c] = pd.Categorical(s, categories=cats).codes.astype(np.float32)
    feats = list(df.columns)
    X = df.to_numpy(np.float32)
    ok = np.isfinite(X).all(1)
    names = sorted(ystr[ok].unique())
    benign = "normal"
    names.remove(benign)
    names = [benign] + names
    y = ystr[ok].map({n: i for i, n in enumerate(names)}).to_numpy(np.int64)
    Xu, yu, cu, hu, st = unique_vectors(X[ok], y)
    od = os.path.join(WORK, "toniot")
    os.makedirs(od, exist_ok=True)
    n = write_pool(os.path.join(od, "all.parquet"), Xu, feats, yu, cu, hu, "all")
    meta = {"dataset": "toniot", "features": feats, "classes": names, "benign_index": 0, "source_files": files,
            "dropped_features": [c for c in ID_COLS + TEXT_COLS], "categorical_codes": cat_maps,
            "rows_dropped_nonfinite": int((~ok).sum()),
            "pools": {"all": {"dedup": st, "classes_before_cap": class_table(yu, cu, names), "written_unique_vectors": n}}}
    save_meta(os.path.join(od, "meta.json"), meta)
    save_json(meta, "summaries", "toniot.json")
    log("toniot prepared", st)


def run_stage(script, cfg_name, cfg):
    with open(os.path.join(HERE, cfg_name), "w") as fh:
        json.dump(cfg, fh, indent=2)
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=WORK)
    log(script, "exit code", r.returncode)


if __name__ == "__main__":
    # stage G / C look for prepared data in prep_out/ and for stage-G outputs in g_out/ relative to the cwd
    for link in ("prep_out", "g_out"):
        p = os.path.join(WORK, link)
        if not os.path.exists(p):
            os.symlink(WORK, p)
    try:
        if "prep" in CFG["stages"]:
            prep()
        if "g" in CFG["stages"]:
            run_stage("g_main.py", "gstage_config.json", CFG["gstage"])
        if "c" in CFG["stages"]:
            run_stage("c_main.py", "cstage_config.json", CFG["cstage"])
    except Exception:
        log("FAILED", traceback.format_exc())
    for link in ("prep_out", "g_out"):          # keep the output folder clean for fetching
        try:
            os.unlink(os.path.join(WORK, link))
        except OSError:
            pass
    log("done")
