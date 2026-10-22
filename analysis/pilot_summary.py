#!/usr/bin/env python3
"""Summarise pilot results: baselines (quality, efficiency) and certified-cascade variants.

usage: python analysis/pilot_summary.py <dataset> [results_root]
"""
import json
import sys
from pathlib import Path

ds = sys.argv[1]
root = Path(sys.argv[2] if len(sys.argv) > 2 else ".results/results") / f"pilot-{ds}" / "run" / "kaggle_output" / ds
base = json.loads((root / "baselines.json").read_text()) if (root / "baselines.json").exists() else {}
casc = json.loads((root / "cascade.json").read_text()) if (root / "cascade.json").exists() else {}
spl = json.loads((root / "splits.json").read_text()) if (root / "splits.json").exists() else {}
print(f"== {ds}: splits {spl.get('splits')}")
print(f"{'model':18s} {'F1(test)':>9s} {'F1(sub)':>8s} {'MCC':>6s} {'bFPR':>7s} {'miss':>7s} {'us/flow':>9s} {'b1 us':>9s} {'size MB':>8s} {'train s':>8s}")
rows = []
for name, r in base.items():
    if "error" in r:
        print(f"{name:18s} ERROR {r['error'].strip().splitlines()[-1][:120]}")
        continue
    rep, sub, t = r.get("report"), r.get("report_sub"), r["timing"]
    f1 = rep["macro_f1"] if rep else float("nan")
    rows.append((name, f1, sub["macro_f1"], t["us_per_flow_b1024_median"]))
    print(f"{name:18s} {f1:9.4f} {sub['macro_f1']:8.4f} {(rep or sub)['mcc']:6.3f} {(rep or sub).get('benign_fpr', float('nan')):7.4f} "
          f"{(rep or sub).get('attack_miss_rate', float('nan')):7.4f} {t['us_per_flow_b1024_median']:9.2f} {t['latency_us_b1_median']:9.1f} "
          f"{r['size_bytes'] / 1e6:8.2f} {r['train_seconds']:8.0f}")
print()
for ename, e in casc.items():
    if "error" in e:
        print(ename, "ERROR", e["error"].strip().splitlines()[-1][:150])
        continue
    er, et = e["expert_report"], e["expert_timing"]
    print(f"-- expert {ename}: F1={er['macro_f1']:.4f} sub={e['expert_report_sub']['macro_f1']:.4f} us/flow={et['us_per_flow_b1024_median']:.2f}")
    for k, s in e["screeners"].items():
        sp = s.get("secure_policy", {})
        print(f"   {k:28s} leaves={s['tree_leaves']:5d} j={s['j_hat']:5d} exit={s['exit_rate']:.3f} nat={s['exit_rate_natural']:.3f} "
              f"F1={s['report']['macro_f1']:.4f} sub={s['report_sub']['macro_f1']:.4f} us/flow={s['timing']['us_per_flow_b1024_median']:7.2f} "
              f"viol={[k2 for k2, v in s['violations'].items() if v]} | secure exit={sp.get('exit_rate', float('nan')):.3f} "
              f"F1={sp.get('macro_f1', float('nan')):.4f} | screenerF1={s['screener_only_macro_f1']:.3f}")
