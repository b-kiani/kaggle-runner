"""Export the CIC IIoT 2025 seed-0 splits (exactly as the experiments derive them) as one compressed
npz for local method development. Only the small dataset is exported."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))

import numpy as np  # noqa: E402

from common import log, out_dir, save_json  # noqa: E402
import data as D  # noqa: E402

for seed in (0,):
    d = D.load("ciciiot2025", seed, None, pool_mode="native")
    arrs = {}
    for s in ("train", "val", "cal_a", "cal_b", "cal_b_src", "test"):
        if s in d:
            arrs[f"X_{s}"] = np.asarray(d[s]["X"], np.float32)
            arrs[f"y_{s}"] = np.asarray(d[s]["y"], np.int16)
            arrs[f"c_{s}"] = np.asarray(d[s]["count"], np.int32)
    p = os.path.join(out_dir("export"), f"ciciiot2025_seed{seed}.npz")
    np.savez_compressed(p, **arrs)
    save_json({"features": d["features"], "classes": d["classes"], "benign_index": d["benign_index"],
               "splits": D.summary(d), "bytes": os.path.getsize(p)}, "export", f"ciciiot2025_seed{seed}.json")
    log("saved", p, os.path.getsize(p) / 1e6, "MB")
log("done")
