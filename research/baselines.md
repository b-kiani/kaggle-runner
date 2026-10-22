# Candidate comparison methods (to finalize in design.md)

## Recent SOTA (2024–2026) — candidates
| Method | Family | Year/venue | Code | Why include | Concerns |
|---|---|---|---|---|---|
| TabPFN-3 (Grinsztajn et al.) | tabular foundation model (transformer, ICL) | arXiv 2605.13986, May 2026 | `pip install tabpfn`, HF Prior-Labs/tabpfn_3 (non-commercial licence; allows evaluation/benchmarking) | newest SOTA; claims #1 on many-class datasets, beats 8h-tuned GBDT up to 1M rows | GPU-heavy; multiclass checkpoint for <200k rows; likely slowest → expected "best accuracy, worst efficiency" |
| TabM (Gorishniy, Kotelnikov, Babenko) | parameter-efficient MLP ensemble (BatchEnsemble), PLR embeddings | ICLR 2025 | `pip install tabm` | strongest tabular DL family; efficient MLP | needs GPU for training; inference cost ~k× MLP |
| Early-exit DNN + reject option (Simioni, Viegas, Santin, Horhulhack) | efficiency-oriented IDS, NSGA-II thresholds | ACM SAC 2025 (+ IEEE IoT-J 2024 offloading) | none; re-implement (2-exit network, softmax confidence, NSGA-II via pymoo) | closest efficiency mechanism; heuristic thresholds (no guarantee) | original uses AlexNet on MAWIFlow; we adapt to tabular MLP/1D-CNN |
| Two-stage DT→soft-voting(RF,XGB,AdaBoost) with MI feature selection (Kuo et al.) | lightweight hierarchical IoT IDS | CMC 2026 | none; re-implement from paper | same 3 datasets (CICIoT2023/CICIoMT2024/Edge-IIoTset), cascade, 26.66 µs/flow on Cortex-A53 | hand-crafted DDoS routing |
| Lightweight CNN-BiLSTM (Jouhari, Benaddi, Ibrahimi) | DL hybrid IoT IDS | IWCMC 2024 (57 cit.) | re-implement | widely cited lightweight DL baseline | UNSW-NB15 originally |
| MSCA-Net (Söğüt, Kayaoğlu, Polat) | multi-scale depthwise conv + SE + LSTM | Sensors 2026 (IoMT) | — | recent IoMT model | needs sequences of 15 records (not valid after shuffled/dedup data) → probably exclude |
| KAN IDS (Emelianova et al.) | Kolmogorov–Arnold network | SBSeg 2025 | — | trend | weak results (binary only; slower/worse than MLP) → exclude or note |
| FT-Transformer (Gorishniy et al.) | attention for tabular | NeurIPS 2021 | rtdl | standard heavy DL | older |
| PALT (Kim 2026, under review) | protocol-aware lightweight transformer | — | GitHub | leakage-aware IIoT | not peer reviewed |

## Classical strong references (reviewers expect)
- XGBoost (hist), LightGBM, Random Forest, (Decision Tree), plain MLP, (Logistic Regression).

## Evidence on what wins under leakage-aware protocols
- Edge-IIoTset strict protocol (Kim 2026): RF 87.9 > XGB 85.4 > LGBM 82.6 > MLP-PLR 80.1 > PALT-PLR 78.7 >
  FT-T 73.6 > MLP 71.9 > 1D-CNN 65.3 (macro-F1, grouped random split, 5 seeds).
- RT-IoT2022 (Panopio 2026 IEEE IoT-J): LightGBM best macro-F1 98.07; 28.8 kB FCNN 94.80 sub-ms.
- NSL-KDD on RPi5 (Alsadoun 2026): LightGBM best macro-F1 .938.
- DataSense 50-class (Firouzi 2025): RF 0.846 > DT 0.831 > CNN 0.777 (F1).
- CICIoT2023 binary dedup (Tolay 2026): XGB F1 .986, RF .984, DT .985.
→ GBDT/RF dominate tabular IDS; TabPFN-3 claims to beat tuned GBDTs.

## Risk-control / efficiency theory to build on
- Learn-then-Test (Angelopoulos, Bates, Candès, Jordan, Lei; AoAS 2025 / arXiv 2110.01052):
  hypotheses H_j: R(λ_j) > α; Hoeffding–Bentkus p-value
  p = min{exp(−n·h1(R̂∧α, α)), e·P(Bin(n,α) ≤ ⌈nR̂⌉)}, h1(a,b)=a log(a/b)+(1−a)log((1−a)/(1−b));
  FWER via fixed-sequence testing; multiple risks → p_j = max_l p_{j,l}; guarantee
  P(sup_{λ∈Λ̂} R(λ) ≤ α) ≥ 1−δ. Guarantees are marginal (not per subgroup) unless risks are defined
  per subgroup.
- Conformal Risk Control (Angelopoulos et al., ICLR 2024) — expectation guarantee, monotone losses.
- Fast yet Safe (Jazbec et al., NeurIPS 2024): risk control for early-exit NNs (vision/LM),
  performance-gap & consistency risks; single network with exits.
- CALM (Schuster et al., NeurIPS 2022): LTT-calibrated early exit for LMs (consistency with full model).
- Selective classification with guaranteed risk (Geifman & El-Yaniv 2017).
