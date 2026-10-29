# Certified fast-path intrusion detection for IoT — study code

This repository contains everything needed to reproduce the study: data preparation, the proposed
certified two-stage detector, all baselines, the benchmark harness, the statistical analysis, the figures
and the manuscript builder. Experiments run as Kaggle kernels driven by GitHub Actions (see README.md).

## Layout

| Path | Content |
|---|---|
| `experiments/prep-data`, `experiments/prep-ciciiot2025` | Leakage-aware preparation of CICIoT2023, CICIoMT2024 and CIC IIoT 2025 (identifier / shortcut removal, canonical hashing, de-duplication with multiplicities, removal of vectors with conflicting labels, per-class caps). |
| `experiments/data-audit` | Dataset audit (duplicates, label conflicts, single-feature shortcut scan, train/test overlap). |
| `lib/data.py` | Splits as a pure function of (vector hash, seed): no feature vector appears in two splits. |
| `lib/certified.py` | The certified router: leaf orders, exact binomial p-values, multi-start fixed-sequence testing (Learn-then-Test). |
| `lib/validation.py` | Re-split validation of the guarantee and the uncertified (plug-in) rule. |
| `lib/cascade_eval.py` | Screener distillation, cascade inference, export of exit rules. |
| `lib/evasion.py` | Screener-guided white-box evasion experiment (efficient vs secure exit policy). |
| `lib/models.py`, `lib/registry.py` | All models behind one interface (fit / predict / single-thread CPU predictor / size / complexity). |
| `lib/bench.py` | Interleaved single-thread CPU benchmark (batch 1 and batch 1024). |
| `templates/gstage` | Stage G (GPU): GPU-trained models for every seed, saved for CPU timing. |
| `templates/tabpfn` | Stage T (GPU): TabPFN-v2 on the shared stratified test subsample. |
| `templates/cstage` | Stage C (CPU): CPU baselines, the proposed method with ablations, validation, sweeps, drift, evasion, and one benchmark of every method on one machine. |
| `tools/make_final.py`, `tools/final_shared.json` | Generates the final experiments from one shared configuration. |
| `analysis/` | Aggregation, statistical tests (Friedman / Nemenyi / Wilcoxon–Holm), tables and figures. |
| `paper/` | Manuscript builder on the journal's Word template, figure sources, reference formatting. |
| `research/` | Literature notes, dataset audit findings and the pre-registered design with dated amendments. |

## Reproduction

1. Run `prep-data` and `prep-ciciiot2025` (CPU kernels) once.
2. `python3 tools/make_final.py` creates `g-*`, `t-*` and `c-*-s*` experiments.
3. Push stage G and stage T kernels (GPU), then the per-seed stage C kernels (CPU) once stage G has
   finished (`tools/after_g.sh`).
4. Fetch results (`tools/kr.py fetch ...`), then run `analysis/aggregate.py`, `analysis/figures.py`.

All randomness is seeded; split membership depends only on the canonical hash of each feature vector
and the seed.
