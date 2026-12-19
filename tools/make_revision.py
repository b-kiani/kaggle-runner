#!/usr/bin/env python3
"""Create the revision experiments (IoT-4746968, round 1) from the final shared configuration.

  python3 tools/make_revision.py

  r-<ds>       CPU   stage R: per-class, Table 11 procedures, budget factor, base rates, evasion comparison,
                     bootstrap effect sizes, chronological evaluation (CIC IIoT 2025)    -> rstage template
  rc-cost      GPU   cost-matched baselines + single-thread timing (Table 10)            -> rcost template
  rp-protocol  CPU   protocol ablation on raw rows (Table 14)                            -> rproto template
  toniot-all   GPU   ToN-IoT: prep + stage G + stage C (Table 17)                        -> toniot template
All read the same prepared data and stage-G/O outputs as the published runs (kernel inputs).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from make_final import POOL, PREP, SHARED, kwargs_for, ours_for, ours_g_for  # noqa: E402

RAW = {"ciciot2023": "madhavmalhotra/unb-cic-iot-dataset", "ciciomt2024": "outstandard09/ciciomt2024",
       "ciciiot2025": "baderbotaiban/cic-iiot-2025-datasense-csv-mirror"}
IIOT_DROP = ["device_name", "device_mac", "timestamp", "timestamp_start", "timestamp_end"]


def mk(template, name, cfg, exp):
    subprocess.run([sys.executable, str(ROOT / "tools" / "mkexp.py"), template, name, json.dumps(cfg),
                    "--experiment-json", json.dumps(exp)], check=True)


def main():
    S = SHARED
    for ds in PREP:
        o = ours_for(ds)
        tasks = ["perclass", "baserate", "factor", "bootstrap", "evasion", "certproc"] + (["chrono"] if ds == "ciciiot2025" else [])
        cfg = {"dataset": ds, "seeds": S["seeds"], "pool_mode": POOL[ds], "weighting": S["weighting"], "caps": S.get("caps"),
               "budgets": o["budgets"], "starts": o["starts"], "expert": o["expert"], "model_kwargs": kwargs_for(ds),
               "tasks": tasks, "certproc_R": 200, "factor_R": 100, "factors": [1.0, 2.0, 3.0, 4.0],
               "attack_shares": [0.1, 0.01, 0.001], "cond_miss_eps": [0.01],
               "evasion": {"n": 2000, "taus": [0.5, 2.0], "n_query": 250}, "bootstrap_B": 1000,
               "bootstrap_methods": ["XGBoost", "CatBoost", "TabM", "RandomForest", "LightGBM", "MLP"], "iiot_drop": IIOT_DROP}
        kernels = [PREP[ds], f"bkiani86/kr-g-{ds}", f"bkiani86/kr-o-{ds}"] + [f"bkiani86/kr-c-{ds}-s{s}" for s in S["seeds"]]
        if ds == "ciciot2023":
            kernels.append("bkiani86/kr-g-ciciot2023-tabm")
        exp = {"accelerator": "cpu", "kernels": kernels, "timeout_seconds": 43200, "fetch_pattern": r".*\.(json|csv|txt|log|md|npz)$"}
        if ds == "ciciiot2025":
            exp["datasets"] = [RAW[ds]]
        mk("rstage", f"r-{ds}", cfg, exp)

    rc = {"datasets": POOL, "weighting": S["weighting"],
          "grid": {"depth": [4, 6, 8], "rounds": [25, 50, 100, 200, 400], "lr": [0.1, 0.3],
                   "rf_trees": [25, 50, 100], "rf_depth": [12, 20, None]},
          "bench": S["bench"]}
    mk("rcost", "rc-cost", rc, {"accelerator": "NvidiaTeslaT4", "timeout_seconds": 43200,
                                "kernels": sorted(set(PREP.values())) + [f"bkiani86/kr-o-{ds}" for ds in PREP],
                                "fetch_pattern": r".*\.(json|log|txt)$"})

    rp = {"datasets": list(PREP), "rows": 600000, "ciciot2023_files": 4, "iiot_drop": IIOT_DROP,
          "leak": {"ciciot2023": ["IAT"], "ciciomt2024": ["IAT"], "ciciiot2025": []},
          "expert_kwargs": {ds: {**kwargs_for(ds)["XGBvec"], "n_estimators": min(kwargs_for(ds)["XGBvec"]["n_estimators"], 1000)}
                            for ds in PREP}}
    mk("rproto", "rp-protocol", rp, {"accelerator": "cpu", "timeout_seconds": 43200, "datasets": sorted(RAW.values()),
                                     "fetch_pattern": r".*\.(json|log|txt)$"})

    # ToN-IoT: same configuration as CICIoMT2024 (single merged pool, expert lr 0.2 early-stopped, scratch specialist)
    ds = "toniot"
    g_models = ["XGBvec", "XGBoost", "CatBoost", "MLP", "EarlyExit-DNN"]
    mkw = kwargs_for("ciciomt2024")
    og = ours_g_for("ciciomt2024")
    base = {"dataset": ds, "seeds": S["seeds"], "pool_mode": "merge", "weighting": S["weighting"],
            "test_sub_per_class": S["test_sub_per_class"], "caps": S.get("caps")}
    oc = ours_for("ciciomt2024")
    oc.update({"ablations": False, "depth_sweep": [], "sweep_eps_cons": [], "sweep_delta": [], "cal_sizes": [],
               "validation": {"R": 200, "n_cal": ["default"]}})
    cfg = {"stages": ["prep", "g", "c"], "hf_repo": "codymlewis/TON_IoT_network",
           "gstage": {**base, "models": g_models, "model_kwargs": mkw, "ours_g": og},
           "cstage": {**base, "cpu_models": S["c_models"], "loaded_models": g_models, "realmlp_twin": None,
                      "model_kwargs": mkw, "bench": S["bench"], "ours": oc}}
    mk("toniot", "toniot-all", cfg, {"accelerator": "NvidiaTeslaT4", "timeout_seconds": 43200,
                                     "fetch_pattern": r".*\.(json|csv|txt|log|md|npz)$"})
    dst = ROOT / "experiments" / "toniot-all"
    shutil.copy(ROOT / "templates" / "gstage" / "main.py", dst / "g_main.py")
    shutil.copy(ROOT / "templates" / "cstage" / "main.py", dst / "c_main.py")


if __name__ == "__main__":
    main()
