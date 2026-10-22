# Study design (draft v1 — fixed before any model training; amended only via dated notes)

## 1. Gap (evidence in field.md)
1. IoT-IDS research is accuracy-saturated but deployment-poor: most proposals miss real-time /
   lightweight requirements (Sallam et al. 2026, *IoT*); evaluation practice is weak (legacy data,
   single dataset, no seeds/tests; Aburomman 2026); leakage and shortcuts inflate results
   (CICIoT2023 ≈55% duplicate rows, IAT shortcut; Edge-IIoTset identifiers; Tolay 2026; Kim 2026).
2. Efficiency mechanisms for IDS (two-stage/hierarchical routing, early exits, reject options) choose
   their routing thresholds heuristically (hand-crafted DDoS filter: Kuo 2026; NSGA-II + operator
   judgement: Simioni/Viegas/Santin SAC 2025, IoT-J 2024). **No guarantee** bounds how much the
   shortcut path degrades detection — a trust problem: an operator cannot know whether the cheap path
   silently lets attacks through, especially rare ones.
3. Distribution-free risk control (LTT, CRC; early-exit risk control in vision/NLP — Jazbec 2024,
   CALM 2022) has not been brought to IoT intrusion detection, and its marginal guarantees ignore
   rare classes (LTT paper's own caveat) — exactly the classes that matter in IDS.

## 2. Contribution (working)
A certified, interpretable two-stage IDS for IoT gateways:
- **Screener**: a shallow, expert-distilled decision tree (≤ depth D) — a few comparisons per flow,
  rules readable by operators, MCU-friendly.
- **Expert**: strong model (chosen on validation; GBDT and/or TabM; possibly a 2-model blend).
- **Certified router**: per-predicted-class exit thresholds on leaf agreement scores, selected by
  Learn-then-Test (Hoeffding–Bentkus p-values, fixed-sequence testing within class, Bonferroni
  across classes) so that, with probability ≥ 1−δ over calibration data, simultaneously for every
  class c the joint disagreement risk R^c ≤ ε_c; in particular the probability that the cascade
  outputs *benign* where the expert flags an attack is ≤ ε_miss (security-asymmetric budget).
- **Label-free recalibration**: risks are defined w.r.t. the expert, so thresholds can be re-certified
  on unlabelled recent traffic after drift (resilience).
- **Leakage-aware, efficiency-aware benchmark** on three recent IoT verticals.

## 3. Datasets (pending audit)
- CICIoT2023 (consumer/smart-home IoT; 105 devices; 34 classes) — Neto et al., *Sensors* 2023.
- CICIoMT2024 (healthcare IoMT; Wi-Fi + MQTT; 19 classes; official capture-level train/test) —
  Dadkhah et al., *Internet of Things* 2024.
- IIoT: Edge-IIoTset (Ferrag et al., IEEE Access 2022; curated v2 parquet by D'hooge 2026) **or**
  CIC IIoT 2025 DataSense (Firouzi et al., *Electronics* 2025) — decide from audit (quality,
  shortcut exposure, class structure).

## 4. Leakage-aware protocol (applies to every model identically)
1. Drop rows with NaN/inf (report counts).
2. Remove identifier / timestamp / capture-artefact features (documented per dataset, incl. CICIoT2023
   `IAT`; audit decides on window-size proxies such as `Number`, `Weight`).
3. Canonical vectors → hash; drop vectors carrying conflicting labels (report).
4. Split by unique vector (group-disjoint): no feature vector appears in two splits. Official
   capture-level split used where it exists (CICIoMT2024 test = official test minus any vector seen
   in training/calibration).
5. Splits: train (fit expert + screener) / cal-A (leaf scores, budget allocation) / cal-B (LTT
   certification) / test. Preprocessing (scaling, encoders, feature selection) fitted on train only.
6. Per-class caps for tractability, identical for all methods; test keeps natural multiplicities of
   its vectors (no leakage since vectors are unseen) so deferral/cost reflect observed traffic;
   macro-F1 additionally reported on distinct test vectors.
7. 5 seeds (seed changes the split, the subsample and model initialisation).

## 5. Metrics
- Detection: macro-F1 (primary), MCC, balanced accuracy, per-class F1/recall, benign FPR, attack
  miss rate. Paired tests across seeds×datasets (Wilcoxon signed-rank with Holm correction;
  Friedman + Nemenyi critical-difference diagram over all methods).
- Efficiency (same CPU, 1 thread): µs/flow at batch 1024 (primary), batch-1 latency (median, p95),
  model size (bytes, serialized), parameters / nodes, analytical ops per flow; for cascades: exit rate
  and expected cost under (i) native traffic mix and (ii) benign-dominant mix (95% benign) by
  re-weighting.
- Guarantee validation: realised per-class disagreement vs ε_c across many random cal/test
  re-splits (fraction of violations must be ≤ δ), deferral rate vs ε.

## 6. Comparison set (pending pilot feasibility)
Recent SOTA (5): TabPFN-3 (2026), TabM (ICLR 2025), early-exit DNN with NSGA-II thresholds (SAC 2025),
two-stage DT→soft-voting ensemble with MI selection (CMC 2026), lightweight CNN-BiLSTM (IWCMC 2024).
Classical: XGBoost, LightGBM, Random Forest, Decision Tree, MLP.
Ablations of ours: expert-only; screener-only; uncertified router (threshold tuned on validation);
global (non-class-conditional) LTT; max-probability score vs leaf-agreement score; tree depth D;
distillation vs label-trained screener; ε, δ sweeps; calibration size n.

## 7. Target (user requirement)
Ours in top-2 of macro-F1 and top-2 of efficiency among the compared methods, with the best-
performing method outside the efficiency top-2. Pursued by iterating expert/screener design on
validation only; test used once per final configuration.

## 8. Pilot (before final protocol is frozen)
P0 data audit (running). P1 per dataset: train classical + TabM (+ TabPFN-3 feasibility) on one seed,
validation metrics + timing; screener candidates' coverage–disagreement curves vs expert.
