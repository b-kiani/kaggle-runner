# Field notes: IoT security / intrusion detection, 2023–2026

Target: MDPI *IoT* (ISSN 2624-831X), SI "Trustworthy and Secure Internet of Things: Cybersecurity,
Privacy and Resilience" (deadline 31 Mar 2027). SI keywords: intrusion detection, resilience, risk
assessment, trust, IIoT, healthcare/wearable IoT, secure architectures.

## Consensus of recent reviews (what the field says is missing)
- **Accuracy is saturated; deployability is not.** Sallam et al. 2026, *IoT* (MDPI, same journal):
  review of 32 IoT-IDS against 10 practical criteria; most meet accuracy but NOT real-time /
  lightweight thresholds; 29/32 rely only on offline datasets; scalability never tested.
  https://consensus.app/papers/details/04b84077e7f056c5999a383b289debe3/
- **Evaluation practice is weak.** Aburomman et al. 2026, *Future Internet*: 88% of dataset-verified
  studies use legacy benchmarks (KDD/NSL, CICIDS, UNSW-NB15); 21% single dataset; only 32% release
  code; 40% significance tests; 36% variance analysis. Proposes checklist: baseline parity, budget
  reporting, multiple seeds, dataset quality (overlap/duplication/label correctness).
  https://consensus.app/papers/details/3a15b55a5c8a532783d40c1525812659/
- **Reported vs operational gap.** Lee et al. 2026: accuracy uninformative under imbalance; base-rate
  fallacy (99% TPR, 1% FPR → <10% precision if attacks <1%); drift; adversaries.
  https://consensus.app/papers/details/0853f160c30a5483946fefcf281f1eee/
- **Leakage/duplicates inflate results.** Raj et al. 2026 (ROUT-4-2023: ~90% rows duplicated; leakage-
  safe protocol drops accuracy to 67–83%). https://consensus.app/papers/details/226a559e0bbc50ffb8a8744fb617d193/
  Roy et al. 2026 (arXiv 2609.28725): shortcut learning (timestamps, IP/MAC); PCAP-disjoint splits;
  random flow splitting inflates recall up to 14 pts; behavioural features → all models ≈ same macro-F1.
- **Context/temporal leakage, cross-dataset failure.** Ait Yahia et al. 2026 (arXiv) review of
  context-aware DL NIDS; Apruzzese et al. 2022 TNSM cross-evaluation (XeNIDS).
- **Classic pitfalls.** Arp et al., "Dos and Don'ts of ML in Computer Security", USENIX Sec 2022 /
  CACM 2024 ("Pitfalls in ML for Computer Security"): sampling bias, label inaccuracy, data snooping,
  spurious correlations, biased parameter selection, inappropriate baseline, inappropriate measures,
  base-rate fallacy, lab-only evaluation, inappropriate threat model.
- Dataset-centric review: Reddy & Kumar 2026, *Frontiers in Big Data* — realism, class imbalance,
  repetitive attack patterns, temporal continuity. TRUSTLab dataset 2026 (*Frontiers Comp. Sci.*):
  recommends file/session-level splits, F1/F2/PR-AUC, consistent CICFlowMeter schemas.
- Other surveys: Rahman et al. 2024 (Cyber Sec. & Appl., 205 cit.), Abdulkareem 2024 (IEEE Access),
  Elouardi 2024 (IEEE Access; hybrid CNN + LLM IDS, recent IoT datasets), Hassan 2025 (ICT Express,
  IoMT IDS survey), Komal et al. 2026 (*Sensors*, 2021–2026 survey: FL, XAI, TinyML, LLM, Transformer),
  Vyas 2024 (FL IDS survey), Al-Haija 2024 (Expert Systems).

## Lightweight / efficient IoT IDS (closest work)
- Kuo et al. 2026, *CMC*: two-stage (DT filters DDoS → soft-voting RF+XGB+AdaBoost) on CICIoT2023,
  validated on CICIoMT2024 + Edge-IIoTset; 99.67% acc; 26.66 µs/flow on Cortex-A53. **Hand-crafted
  routing, no guarantees, accuracy-centric.** https://consensus.app/papers/details/ebcf1d5525fb5d11be1251c28f17f3f0/
- Panopio et al. 2026, *IEEE IoT J*: 8 models on RT-IoT2022 across edge–fog–cloud; LightGBM best
  macro-F1 98.07%; 28.8 kB FCNN 94.80% sub-ms; quantization can increase latency for tiny models;
  statistical tests; ONNX vs C codegen. https://consensus.app/papers/details/70a05b82e5955355b7c581afb3acd41f/
- Alsadoun et al. 2026 (ICIICE): 9 models on NSL-KDD on Raspberry Pi 5; LightGBM best (macro-F1 .938);
  TinyMLP/TFLite-CNN >97% acc with minimal footprint.
- Jouhari et al. 2024 (IWCMC, 57 cit.): lightweight CNN-BiLSTM on UNSW-NB15.
- Tahori et al. 2026, *Future Internet*: DT + class-biased expert trees, "conditional counter-inspection",
  5G-NIDD binary. Weber et al. 2026 IEEE Access: WebAssembly IDS evaluation (RF best trade-off).
- **Early exit / offloading with reject option (PUCPR group):** Simioni, Viegas, Santin et al.,
  "An Early Exit DNN for Fast Inference Intrusion Detection", ACM SAC 2025; "An Energy-efficient
  Intrusion Detection Offloading Based on DNN for Edge Computing", IEEE IoT J 2024. MAWIFlow (2016
  backbone traffic). Thresholds chosen by **NSGA-II + operator judgment; explicitly no formal/statistical
  guarantee**. Temperature scaling for calibration. de Oliveira et al. 2024 IJCNN: reject option for SCADA.
- Collaborative P4-SDN DDoS detection with early-exit NNs (arXiv 2509.12291, 2025).

## Trustworthiness: uncertainty, conformal, abstention
- Li 2026 (arXiv 2609.19241): robust conformal IDS for LLM-based detectors (coverage under feature
  perturbation); CIC-IDS-2018, RT-IoT2022, HIKARI-2021. Not about efficiency.
- NeutroSENSE (arXiv 2507.00003): indeterminacy-aware IDS (abstain).
- Class-conditional conformal prediction for anomaly detection under extreme imbalance (MAKE 2026).
- General ML: Learn-then-Test (Angelopoulos, Bates, Candès, Jordan, Lei, arXiv 2110.01052 / AoAS 2025);
  Conformal Risk Control (Angelopoulos et al., ICLR 2024); **Fast yet Safe: Early-Exiting with Risk
  Control (Jazbec et al., NeurIPS 2024)** — risk control for early-exit networks (vision/LM), not
  security; CALM (Schuster et al., NeurIPS 2022) — LTT-calibrated early exit for LMs; Selective
  classification with guaranteed risk (Geifman & El-Yaniv 2017); SelectiveNet (2019).
- No prior work found (so far) on **statistically risk-controlled cascades / early exits for IoT IDS**,
  nor on **class-conditional (per-attack) guarantees** for efficient IDS.

## Model families appearing as 2024–2026 "SOTA" in IoT IDS
- Tabular foundation models: TabPFN-based IDS for IIoT (Supercomputing 2024, s11227-024-06166-x);
  "Optimizing IoT Intrusion Detection with Tabular Foundation Models for Smart City Forensics"
  (arXiv 2604.11394, 2026).
- KAN: "Optimizing IoT Threat Detection with KANs" (arXiv 2508.05591, 2025); CKAN (convolutional KAN)
  for IoT IDS; TFKAN (transformer + KAN).
- Mamba / selective SSM: ITMO 2025 "Resource-efficient network attack detection using selective SSMs".
- Tsetlin machine IDS for IoMT (arXiv 2604.03205, 2026).
- CNN-BiLSTM / CNN-Transformer hybrids (many), GBDTs (LightGBM/XGBoost/CatBoost) consistently strong.
- LLM-based IDS (2024–2026) — heavy; not edge-friendly.

## Drift / resilience (for related work + drift experiment)
- ReCDA (Yang et al., KDD 2024; TDSC 2025): self-supervised concept-drift adaptation for NIDS.
- FADES (Barrett et al., *Electronics* 2026): conformal-evaluation drift detection for streaming IDS.
- Komarchesqui et al. 2026 (IEEE Access): survey of concept-drift-resilient NIDS.
- Obaidat et al. 2026 (*Sensors*): RF + Isolation Forest + KS drift monitoring on CICIoT2023 with a
  chronological file-level 80/20 split (natural 2.35% benign); leave-one-family-out (MITM) test.
- ONIDS (Nitish et al., *Comput. Secur.* 2024): class-imbalance and drift invariant online botnet IDS.

## Adversarial evasion (for the security discussion of exit policies)
- Vitorino et al. 2023 (*Ann. Telecommun.*): realistic constrained evasion (A2PM) — tree ensembles
  susceptible; adversarial training helps. SoK on realistic adversarial NID (Vitorino 2023).
- Debicha et al. 2023 (*Comput. Secur.*): Adv-Bot realistic botnet evasion.
- Yao et al. 2025 (IEEE IoT-J): packet-level adversarial traffic (PATG) vs DL NIDS on CICIoT23/Kitsune.
- Catillo et al. 2024 (ARES): problem-space perturbations via traffic control.
- Espindola et al. 2026 (*Comput. Sci. Rev.*) and Alatawi 2026 (IEEE Access, 186 studies): surveys —
  most reported evasion is feature-space and optimistic about attacker knowledge.
→ Design consequence for the cascade: a "secure" exit policy that never clears traffic as benign at
  the cheap stage (benign leaves always defer) cannot be used to bypass the expert by evading the
  screener; the full policy is efficient but its benign exits are a bypass surface (ε_miss certified
  only for natural traffic).

## Knowledge distillation / interpretable lightweight IDS (distinguish from our distilled screener)
- Umair et al. 2025 (IEEE TCE): KD teacher→student DNN, N-BaIoT & CICIoT2023, 263k→120k params.
- AL-Nomasy et al. 2025 (*Comput. Secur.*): DistillGuard, transformer teacher, selective gradient KD.
- Yagiz et al. 2025 (arXiv): LENS-XAI, KD + VAE (Edge-IIoTset etc.).
- Ma et al. 2026 (ICIoTML): LightKD on CICIoT2023 — KD + pruning + dynamic quantization, 49.4× smaller.
- Badhan 2026 (*Discover Sensors*): neuro-symbolic distilled IDS on Edge-IIoTset (macro-F1 93.5%).
- Le et al. 2022 (*Sensors*, 198 cit.): DT/RF + SHAP explanations for IoT IDS.
→ All compress a model into ONE smaller model used for every flow; none decide per flow when the cheap
  model's answer is trustworthy, and none certify the accuracy cost of using it.

## Closest prior work found on 2026-10-23 (must be cited and differentiated)
- Zhao, B.-G.; Zhan, Y. "Risk-Controlled Lightweight IoT Intrusion Detection via SHAP-Guided Feature
  Pruning and Conformal Prediction", IEEE SmartIoT 2026, pp. 39–46, doi 10.1109/smartiot70864.2026.00014.
  Grouped 8-class CICIoT2023; LightGBM pruned 46→15 features by SHAP; split conformal prediction as a
  selective rule: singleton sets accepted, non-singleton/empty sets deferred (reject rate 0.08 at 90%
  target coverage; accepted macro-F1 0.92). → marginal coverage guarantee of prediction sets on ONE
  model with abstention; no expert fallback/cascade, no per-class recall or miss guarantee, no
  efficiency gain from routing, no recalibration under drift, single dataset (grouped classes).
- Kumar, S.; Musale, V. "An Early-Exit Hybrid Intrusion Detection Architecture for Resource-Constrained
  IoT Edge Devices", ICCUBEA 2026, doi 10.1109/iccubea69821.2026.11702467 (heuristic early exit).
- de Oliveira, Viegas, Santin et al., IJCNN 2024 (reject option for SCADA NIDS), doi 10.1109/ijcnn60899.2024.10650735.
- Dhaou, F.M. IEEE Access 14:144218 (2026): correlation-based leakage screening is insufficient for
  IoT/IIoT IDS benchmarks (redundant/shortcut features) → supports our leakage-aware protocol.
- Jang, S. et al. "Compute-Adaptive Risk Control: A Finite-Sample Calibration Layer for Early-Exit and
  Cascade Inference", IEEE Access 2026 — general (vision/LM/diagnostic) cascade/early-exit certification:
  lowest declared-cost policy certified within pre-specified chains (multi-chain), reports infeasibility.
  → closest methodological relative of our multi-start fixed-sequence testing; NOT security-specific:
  no attack-miss risk, no per-class (rare attack / benign false-alarm) recall control, no secure policy,
  no label-free recalibration, no interpretable tree fast path, no IDS evaluation. Cite + differentiate;
  do not claim multi-chain testing itself as new.
- Khazem, S. "SAFE-KD: Risk-Controlled Early-Exit Distillation for Vision Backbones", arXiv 2026 (CRC on
  selective misclassification among early exits; vision).
