#!/usr/bin/env python3
"""Create the second-round revision experiments (IoT-4746968).

  r3x-<ds>      CPU  leaf-level export of the published models (no features), for analysis/revision2.py
  r3e-<ds>[-x]  CPU  the same query attack on every model, CERTA included (Table 16)       -> rstage template
  rcf-<ds>      CPU  CERTA retrained and certified with label-conflicting vectors kept     -> rconflict template
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from make_final import POOL, PREP, SHARED, kwargs_for, ours_for, ours_g_for  # noqa: E402
from make_revision import IIOT_DROP, RAW, mk  # noqa: E402

NPZ = r".*\.(json|csv|txt|log|md|npz)$"


def main():
    S = SHARED
    for ds in PREP:
        o = ours_for(ds)
        base = {"dataset": ds, "pool_mode": POOL[ds], "weighting": S["weighting"], "caps": S.get("caps"),
                "budgets": o["budgets"], "starts": o["starts"], "expert": o["expert"], "model_kwargs": kwargs_for(ds),
                "iiot_drop": IIOT_DROP}
        kern = [PREP[ds], f"bkiani86/kr-g-{ds}", f"bkiani86/kr-o-{ds}"]
        exp = {"accelerator": "cpu", "kernels": kern, "timeout_seconds": 43200, "fetch_pattern": NPZ}
        x = dict(exp)
        if ds == "ciciiot2025":
            x["datasets"] = [RAW[ds]]
        mk("rstage", f"r3x-{ds}", {**base, "seeds": S["seeds"], "tasks": ["export"]}, x)
        parts = {"-a": [0, 1], "-b": [2, 3], "-c": [4]} if ds == "ciciot2023" else {"": S["seeds"]}
        for sfx, seeds in parts.items():
            mk("rstage", f"r3e-{ds}{sfx}", {**base, "seeds": seeds, "tasks": ["evasion3"],
                                            "evasion": {"n": 2000, "taus": [0.05, 0.1, 0.25, 0.5, 2.0], "xgb_taus": [0.5, 2.0]}}, exp)
        prep = json.loads((ROOT / "experiments" / ("prep-ciciiot2025" if ds == "ciciiot2025" else "prep-data") / "prep_config.json").read_text())[ds]
        cfg = {"dataset": ds, "modes": ["removed", "majority", "class"], "benign": prep["benign"], "drop": prep["drop"], "cap": prep["cap"],
               "gstage": {"dataset": ds, "seeds": S["seeds"], "pool_mode": "native", "weighting": S["weighting"],
                          "test_sub_per_class": S["test_sub_per_class"], "caps": S.get("caps"), "models": ["XGBvec"],
                          "model_kwargs": kwargs_for(ds), "ours_g": ours_g_for(ds)}}
        mk("rconflict", f"rcf-{ds}", cfg, {"accelerator": "cpu", "timeout_seconds": 43200, "datasets": [RAW[ds]],
                                           "fetch_pattern": NPZ})
        shutil.copy(ROOT / "templates" / "gstage" / "main.py", ROOT / "experiments" / f"rcf-{ds}" / "g_main.py")
    o = ours_for("ciciomt2024")            # ToN-IoT uses the CICIoMT2024 settings (tools/make_revision.py)
    mk("rstage", "r3x-toniot", {"dataset": "toniot", "pool_mode": "merge", "weighting": S["weighting"], "caps": S.get("caps"), "budgets": o["budgets"],
                                "starts": o["starts"], "expert": o["expert"], "model_kwargs": kwargs_for("ciciomt2024"), "iiot_drop": IIOT_DROP,
                                "seeds": S["seeds"], "tasks": ["export"]},
       {"accelerator": "cpu", "kernels": ["bkiani86/kr-toniot-all"], "timeout_seconds": 43200, "fetch_pattern": NPZ})


if __name__ == "__main__":
    main()
