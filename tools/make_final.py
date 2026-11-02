#!/usr/bin/env python3
"""Create the final experiments (stages G, T, C) for every dataset from one shared configuration.

  python3 tools/make_final.py [--suffix v1]

Every stage re-derives identical splits from (vector hash, seed); stage C reads stage G's models.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREP = {"ciciot2023": "bkiani86/kr-prep-data", "ciciomt2024": "bkiani86/kr-prep-data",
        "ciciiot2025": "bkiani86/kr-prep-ciciiot2025"}
POOL = {"ciciot2023": "native", "ciciomt2024": "merge", "ciciiot2025": "native"}

SHARED = json.loads((ROOT / "tools" / "final_shared.json").read_text())


def kwargs_for(ds):
    """Shared model kwargs with per-dataset overrides (e.g. the expert's rounds chosen by rule D2)."""
    mk_ = {k: dict(v) for k, v in SHARED["model_kwargs"].items()}
    for name, kw in SHARED.get("dataset_overrides", {}).get(ds, {}).get("model_kwargs", {}).items():
        mk_[name] = {**mk_.get(name, {}), **kw}
    return mk_


def ours_for(ds):
    o = dict(SHARED["ours"])
    o.update(SHARED.get("dataset_overrides", {}).get(ds, {}).get("ours", {}))
    return o


def ours_g_for(ds):
    """Stage-G part of the proposed detector: screener, certified exit sets, specialists."""
    o = ours_for(ds)
    g = {"reference": o["expert"], "depth": o["depth"], "min_leaf": o["min_leaf"], "budgets": o["budgets"],
         "specialist": dict(SHARED["specialist"])}
    g["specialist"].update(SHARED.get("dataset_overrides", {}).get(ds, {}).get("specialist", {}))
    if "starts" in o:
        g["starts"] = o["starts"]
    return g


def mk(template, name, cfg, exp):
    subprocess.run([sys.executable, str(ROOT / "tools" / "mkexp.py"), template, name, json.dumps(cfg),
                    "--experiment-json", json.dumps(exp)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="")
    ap.add_argument("--datasets", nargs="*", default=list(PREP))
    ap.add_argument("--capture", action="store_true", help="also create the CICIoMT2024 capture-split run")
    ap.add_argument("--rerun", nargs="*", default=None,
                    help="DS MODEL SEED [SEED...]: re-run one baseline for some seeds (stage G + stage C timing)")
    a = ap.parse_args()
    sfx = f"-{a.suffix}" if a.suffix else ""
    S = SHARED
    if a.rerun:
        make_rerun(a.rerun[0], a.rerun[1], [int(x) for x in a.rerun[2:]], sfx)
        return
    for ds in a.datasets:
        base = {"dataset": ds, "seeds": S["seeds"], "pool_mode": POOL[ds], "weighting": S["weighting"],
                "test_sub_per_class": S["test_sub_per_class"], "caps": S.get("caps")}
        # stage G (GPU baselines) and stage O (GPU part of ours: reference, screener, certification,
        # specialists) are separate kernels so the baselines can start while ours is still being finalised
        ref = ours_for(ds)["expert"]
        g = {**base, "models": [m for m in S["g_models"] if m != ref], "model_kwargs": kwargs_for(ds)}
        mk("gstage", f"g-{ds}{sfx}", g, {"accelerator": "NvidiaTeslaT4", "kernels": [PREP[ds]]})
        o = {**base, "models": [ref], "model_kwargs": kwargs_for(ds), "ours_g": ours_g_for(ds)}
        mk("gstage", f"o-{ds}{sfx}", o, {"accelerator": "NvidiaTeslaT4", "kernels": [PREP[ds]]})
        t = {**base, "seeds": S.get("tabpfn_seeds", S["seeds"]), "kwargs": S["tabpfn"]}
        mk("tabpfn", f"t-{ds}{sfx}", t, {"accelerator": "NvidiaTeslaT4", "kernels": [PREP[ds]]})
        # stage C: one CPU kernel per seed (each reads the dataset's stage-G output)
        for seed in S["seeds"]:
            c = {**base, "seeds": [seed], "cpu_models": S["c_models"], "loaded_models": S["loaded_models"],
                 "realmlp_twin": S["model_kwargs"].get("RealMLP", {}), "model_kwargs": kwargs_for(ds),
                 "bench": S["bench"], "ours": ours_for(ds)}
            c["realmlp_twin"] = {k: v for k, v in c["realmlp_twin"].items() if k != "n_epochs"}
            mk("cstage", f"c-{ds}{sfx}-s{seed}", c, {"accelerator": "cpu",
                                                     "kernels": [PREP[ds], f"bkiani86/kr-g-{ds}{sfx}",
                                                                 f"bkiani86/kr-o-{ds}{sfx}"],
                                                     "fetch_pattern": r".*\.(json|csv|txt|log|md|npz)$"})
    if a.capture:
        make_capture_split(sfx)


def make_rerun(ds, model, seeds, sfx=""):
    """Re-run one baseline for the given seeds after a fix (stage G fit + stage C single-thread timing)."""
    S = SHARED
    tag = model.lower()
    base = {"dataset": ds, "seeds": seeds, "pool_mode": POOL[ds], "weighting": S["weighting"],
            "test_sub_per_class": S["test_sub_per_class"], "caps": S.get("caps")}
    gname = f"g-{ds}-{tag}{sfx}"
    mk("gstage", gname, {**base, "models": [model], "model_kwargs": kwargs_for(ds)},
       {"accelerator": "NvidiaTeslaT4", "kernels": [PREP[ds]]})
    for seed in seeds:
        c = {**base, "seeds": [seed], "cpu_models": [], "loaded_models": [model], "realmlp_twin": None,
             "model_kwargs": kwargs_for(ds), "bench": S["bench"], "ours": None}
        mk("cstage", f"c-{ds}-{tag}{sfx}-s{seed}", c, {"accelerator": "cpu", "kernels": [PREP[ds], f"bkiani86/kr-{gname}"],
                                                       "fetch_pattern": r".*\.(json|csv|txt|log|md|npz)$"})


def make_capture_split(sfx=""):
    """CICIoMT2024 under the official capture split (secondary robustness analysis, 3 seeds): a small stage G
    (reference expert, screener, certified exit sets, specialists) and a CPU stage C with the CPU baselines,
    source- vs target-pool calibration and label-free recalibration."""
    S = SHARED
    ds = "ciciomt2024"
    gname = f"g-{ds}-capture{sfx}"
    g = {"dataset": ds, "seeds": S["seeds"][:3], "pool_mode": "native", "weighting": S["weighting"],
         "test_sub_per_class": S["test_sub_per_class"], "caps": S.get("caps"), "models": [ours_for(ds)["expert"]],
         "model_kwargs": kwargs_for(ds), "ours_g": ours_g_for(ds)}
    mk("gstage", gname, g, {"accelerator": "NvidiaTeslaT4", "kernels": [PREP[ds]]})
    o = ours_for(ds)
    o.update({"extra_experts": [], "ablations": False, "depth_sweep": [], "sweep_eps_cons": [], "sweep_delta": [],
              "cal_sizes": [], "validation": {"R": 100, "n_cal": ["default"]}, "evasion": None})
    c = {"dataset": ds, "seeds": S["seeds"][:3], "pool_mode": "native", "weighting": S["weighting"],
         "test_sub_per_class": S["test_sub_per_class"], "caps": S.get("caps"),
         "cpu_models": ["DecisionTree", "LightGBM", "RandomForest"], "loaded_models": [ours_for(ds)["expert"]],
         "realmlp_twin": None, "model_kwargs": kwargs_for(ds), "bench": {"rounds": 1, "n_single": 60, "n_batches": 6},
         "ours": o}
    mk("cstage", f"c-{ds}-capture{sfx}", c, {"accelerator": "cpu", "kernels": [PREP[ds], f"bkiani86/kr-{gname}"],
                                             "fetch_pattern": r".*\.(json|csv|txt|log|md|npz)$"})


if __name__ == "__main__":
    main()
