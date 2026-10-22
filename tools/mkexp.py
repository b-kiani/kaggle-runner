#!/usr/bin/env python3
"""Create an experiment folder from a template plus a JSON config.

  python tools/mkexp.py TEMPLATE NAME CONFIG_JSON_STRING_OR_FILE [--experiment-json JSON]

Copies templates/TEMPLATE/* to experiments/NAME/, writes the config as <template>_config.json and
experiment.json (Kaggle settings; always includes the shared lib).
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("template")
ap.add_argument("name")
ap.add_argument("config")
ap.add_argument("--experiment-json", default="{}")
a = ap.parse_args()
src = ROOT / "templates" / a.template
dst = ROOT / "experiments" / a.name
dst.mkdir(parents=True, exist_ok=True)
for p in src.iterdir():
    if p.is_file():
        shutil.copy(p, dst / p.name)
cfg_src = a.config.strip()
cfg = json.loads(cfg_src) if cfg_src.startswith("{") else json.loads(Path(cfg_src).read_text())
(dst / f"{a.template}_config.json").write_text(json.dumps(cfg, indent=2))
exp = {"accelerator": "NvidiaTeslaT4", "internet": True, "include": ["lib"], "timeout_seconds": 43200}
exp.update(json.loads(a.experiment_json))
(dst / "experiment.json").write_text(json.dumps(exp, indent=2))
print("created", dst)
