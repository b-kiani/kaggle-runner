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

---
## Amendment 1 (2026-10-22, after audit + prep; before any pilot result)
- Datasets: CICIoT2023 (34 classes; IAT dropped; vector-disjoint split), CICIoMT2024 (19 classes;
  official capture-level split, test vectors seen in train removed, conflicted vectors dropped).
  Edge-IIoTset excluded: after removing session identifiers 14.17M packets collapse to 103,502 unique
  unambiguous vectors and several attack classes have none (DDoS_UDP/ICMP, Port_Scanning, Ransomware,
  OS_Fingerprinting = 0; DDoS_TCP = 1). Third dataset to be chosen from DataSense (CIC IIoT 2025) and
  CIC IoT-DIAD 2024 by the viability check (kernel kr-candidates3).
- Splits: single pool → train 50% / val 5% / cal-A 15% / cal-B 15% / test 15% (cal-B and test equal so
  class mixes match under equal caps); CICIoMT2024 → official train: train 75 / val 5 / cal-A 10 /
  cal-B(src) 10; official test: cal-B 50 / test 50. Caps per class: train 30k, val 5k, cal-A/B, test 20k.
- p-values: exact one-sided binomial (all controlled losses are 0/1) — uniformly tighter than HB.
- Leaf orders: budget-greedy, clean-first, attack-first; multi-start fixed-sequence testing at δ/3 each.

## Formal method (for the paper)
Setting. Flow feature vector x ∈ R^d, label y ∈ {0,…,K−1}, 0 = benign. Expert f_E: R^d → [K] (strong,
costly c_E per flow). Screener: decision tree T with leaves ℓ ∈ L; leaf prediction c(ℓ); cost c_T ≪ c_E.
Policy: exit set S ⊆ L. Cascade output f_S(x) = c(ℓ(x)) if ℓ(x) ∈ S else f_E(x).
Expected cost: C(S) = c_T + c_E · P(ℓ(X) ∉ S).

Controlled risks (all losses binary, all nondecreasing in S):
  R_miss(S)  = P( ℓ(X) ∈ S, c(ℓ(X)) = 0, f_E(X) ≠ 0 )                      (label-free; security)
  R_cons(S)  = P( ℓ(X) ∈ S, c(ℓ(X)) ≠ f_E(X) )                            (label-free)
  R_k(S)     = P( f_E(X) = k, ℓ(X) ∈ S, c(ℓ(X)) ≠ k | Y = k ),  k ≥ 1     (labelled; per attack class)
Budgets ε_miss, ε_cons, ε_k = max(ε_rec, 2·ε_min(n_k)), ε_min(n) = 1 − δ^{1/n} (smallest budget
certifiable with zero observed losses).

Consequences of R ≤ budgets: P(f_S ≠ f_E) ≤ ε_cons; P(cascade clears an attack the expert flags) ≤
ε_miss; for every attack class k, Recall_S(k) ≥ Recall_E(k) − ε_k (the cascade can only lose recall on
points the expert gets right and an exit leaf gets wrong).

Procedure (Learn-then-Test). Split A: build orders π^(1..m) of candidate leaves (fixed before seeing
split B). For start s and prefix length j: S_j^(s) = first j leaves of π^(s). Null H_{s,j}: some risk of
S_j^(s) exceeds its budget. p-value p_{s,j} = max_r BinomCDF(n_r·R̂_r ; n_r, ε_r) on split B (n_r = |B|
or n_k). For each start, fixed-sequence test at level δ/m; ĵ_s = largest prefix whose hypotheses are
all rejected. Choose ŝ = argmax_s exit fraction of S_{ĵ_s}^(s) on split B.

Proposition. If split B is i.i.d. (exchangeable) with test traffic and independent of T, f_E and the
orders, then with probability ≥ 1 − δ over split B, every controlled risk of the selected policy
S_ĵŝ^(ŝ) is within its budget.
Proof sketch. (i) For binary losses with mean R ≥ ε, P(Bin(n,R) ≤ k) ≤ P(Bin(n,ε) ≤ k) → each per-risk
p-value is valid; class-conditional ones are valid conditionally on n_k (class-k samples i.i.d. from
P(X|Y=k)), and ε_k depends on n_k only. (ii) max over risks is valid for the composite null (union).
(iii) Fixed-sequence testing controls FWER at δ/m within a start; Bonferroni over m starts → FWER ≤ δ
for all tested hypotheses jointly. (iv) On the event that no true null is rejected (prob ≥ 1−δ),
every certified policy (in particular the selected one, chosen after testing) satisfies all budgets.
(ĵ = 0 gives S = ∅, which trivially satisfies all budgets.)

Label-free recalibration. R_miss and R_cons need only f_E's outputs, so S can be re-certified on
unlabelled recent traffic after drift (running the expert on the calibration sample once).
Secure policy. Restrict candidates to attack leaves (c(ℓ) ≠ 0): the cheap stage never clears traffic,
so evading the screener cannot bypass the expert (R_miss ≡ 0).

Algorithm 1 (offline): train f_E on train; train T on (X_train, f_E(X_train)) (distillation), depth D;
on split A compute per-leaf loss counts → orders; on split B run multi-start FST → S.
Algorithm 2 (online): ℓ ← T(x) (≤ D comparisons); if ℓ ∈ S return c(ℓ) else return f_E(x).

---
## Amendment 2 (2026-10-23, written BEFORE the pilot-3/4 results are seen)
Lessons from pilots 1–2 (seed 0): (i) one-vs-all GBDT experts (XGBoost: 30k trees for 34 classes) cost
~0.9 ms/flow on one CPU thread, so a cascade on them cannot be cheap; vector-leaf GBDTs (CatBoost
multiclass; XGBoost multi_output_tree) pay one tree per round instead of one per class per round;
(ii) inverse-frequency weighting makes LightGBM stop after ~30 rounds and lowers rare-class precision;
(iii) CICIoMT2024's official capture split leaves benign traffic unrecognisable for every model
(benign recall ≈ 0) → main protocol = merged vector-disjoint pool; the official capture split is kept
as a capture-shift robustness analysis (CPU run, 3 seeds).
Decision rules (made on cal-A of seed 0 — never on test):
  D1 weighting: "none" vs "balanced" for every learner, by mean cal-A macro-F1 of the GBDTs and the MLP
     over the three datasets; ties/mixed → "none" (library defaults; TabPFN/RealMLP have no weighting).
  D2 expert: the vector-leaf GBDT configuration with the highest mean cal-A macro-F1 whose single-thread
     cost is ≤ 15 µs/flow (batch 1024) at its early-stopped size; if none qualifies, truncate rounds to
     the budget along the cal-A frontier.
  D3 screener depth D = 20 (pilot 2: exits saturate between 20 and 24), min_leaf 20; budgets unchanged
     (δ 0.05, ε_miss 0.001, ε_cons 0.01, ε_recall 0.01).
Efficiency metric: primary = median single-thread CPU µs/flow at batch 1024 on the DE-DUPLICATED test
split (the same flows as the detection metrics); secondary = the same benchmark on the natural traffic
mix (vectors drawn by multiplicity) and on a benign-dominant mix (computed from per-class exit rates).
All methods are timed in one process on one machine (stage C), interleaved over 3 rounds.

---
## Amendment 3 (2026-10-29, written BEFORE any final run; evidence: pilot 6 / sim1 calibration data and a
## local re-analysis of CIC IIoT 2025 seed 0 — calibration splits only for every decision)
Diagnosis. With unweighted experts the certified exit set was limited by the ORDER, not by the budgets:
on CIC IIoT 2025 the fixed-sequence test stopped after 25–28 leaves (exit 0.53–0.70) while the realised
disagreement was 0.04% against a 1% budget. Cause: one leaf with a few losses for a small class (e.g.
mirai-udp vs mirai-syn) placed early in the order blocks every later leaf; split A is also not
exchangeable with deployment traffic under the temporal IIoT protocol (A comes from the earlier period).
An order learned on the calibration data itself reaches 0.80–0.86 (oracle, not valid) — the headroom.
Changes (procedure only; the guarantee and the budgets are unchanged):
  C1 Feasibility pass: after the base order (budget-per-traffic or agreement lower bound), every leaf whose
     losses would push any cumulative risk past the binomial critical count of the testing split (counts
     rescaled from the ordering split) is moved to the back.
  C2 Two kinds of starts: orders learned on split A and tested on all of split B; orders learned on a
     uniformly random half B1 of split B and tested on the other half B2. Four starts
     {A, B1} x {budget, agreement}, each tested at delta/4; the certified policy with the largest exit
     fraction on B is kept (valid: every order is independent of the data it is tested on; Bonferroni).
  C3 Per-class budgets eps_k = max(eps_rec, 2 eps_min(n_k)) use the class counts of each start's testing
     split; the kept policy reports the budgets it was certified at.
  C4 Candidates: every leaf with at least one flow in the ordering split (was: >= 5 flows in A).
  Ablations keep the Amendment-1 procedure (three orders on A, no feasibility pass) for comparison.
Local evidence (IIoT seed 0, d8 lr0.1 expert, depth-30/min-leaf-5 screener): exit 0.678 -> 0.775 (macro-F1
0.7782 vs expert 0.7812); re-split validation (R = 100): 0 violations; uncertified plug-in rule: 20%.
  C2 (revised before the final runs): five starts — A:feasible_budget, A:attack_first, A:feasible_agreement,
     B1:feasible_budget, B1:feasible_agreement — each at delta/5 (best of the Amendment-1 and Amendment-3
     orders on all three datasets, sim1 + local analysis, calibration data only).

---
## Amendment 4 (2026-11-02, BEFORE the final runs of the proposed detector; pilots 7–9, seed 0, decisions on cal-A)
Design: the deployed detector = screener T + certified exit set S + a SPECIALIST f_D for deferred flows
(Viola–Jones cascade principle: a later stage is trained on what the earlier stage passes on).
  R  Reference expert f_R (defines the guarantee, is the distillation target, and is the fallback slow path
     whenever S is re-certified, e.g. label-free after drift) is chosen by rule D2 (15 µs/flow budget):
     CICIoT2023 vector-leaf XGBoost d8 lr 0.2 truncated at 300 rounds; CICIoMT2024 d8 lr 0.2 early-stopped
     (~275); CIC IIoT 2025 d8 lr 0.1 early-stopped (~312).
  S  Screener depth 30, min_leaf 5 (highest cal-B exit share in pilot 6 on CICIoT2023/IoMT; IIoT local).
  F  Specialist: vector-leaf XGBoost d8 lr 0.2 trained on the training flows the certified policy defers,
     early-stopped on deferred validation flows; variant per dataset = cal-A-best cascade macro-F1 among
     {scratch, warm-started from the first 100 rounds of f_R} within the 15 µs/flow budget:
     CICIoT2023 scratch (cap 300 rounds), CICIoMT2024 scratch (cap 370, early-stopped ~200),
     CIC IIoT 2025 warm (cap 350, early-stopped ~190). One specialist per deployed policy (main, secure).
  Pilot 9 (D2 reference) vs pilot 8 (early-stopped lr 0.1 reference): same cal-A macro-F1 (CICIoT2023 0.7382
  vs 0.7391; IoMT 0.8064 vs 0.8063) at ~25–30% lower cascade cost, and a deployable fallback.
Every other variant (ablations, sweeps, drift) uses f_R as its slow path; the guarantee is stated against f_R.

---
## Amendment 5 (2026-11-02, after the final runs)
- Final runs complete (g-/o-/c- per dataset, 5 seeds; IoMT capture split, 3 seeds). No configuration of the
  proposed method was changed after seeing test results. Efficiency outcome reported as measured: ours 2nd
  cheapest on CICIoMT2024 and CIC IIoT 2025, 4th on CICIoT2023 (the specialist dominates the cost there),
  3rd by average rank overall (behind the decision tree and the early-exit DNN); best macro-F1 rank.
- Baseline fix: TabM failed on CICIoT2023 seeds 0, 1, 4 (rtdl compute_bins: a feature constant after the
  quantile transform). Fix = drop post-transform constant columns (no-op otherwise); those three fits re-run
  (g-ciciot2023-tabm) and timed in separate CPU sessions (c-ciciot2023-tabm-s*). TabM is the slowest method,
  so no other method's cost rank can change.
- Per-class recall budgets: the realised test loss of the fast path never exceeded the certified eps_k
  (0/445 class-seed pairs); in CIC IIoT 2025 only benign is certified at 0.01 (small calibration counts).

---
## Amendment 6 (2026-12-28, second revision of IoT-4746968; written while the runs marked * were still pending)
Everything here was decided AFTER the main results were known, in answer to the reviewer. It is reported as such.
- Conditional miss risk R_miss|A (share of expert-flagged flows cleared as benign) added to the certificate with budget
  0.2% = the bound implied by eps_miss = 0.1% at the smallest flagged share (0.53), 0.19%, rounded up. The value was
  derived from flagged shares, not losses. Result: all 15 published exit sets unchanged leaf for leaf. At a budget of
  0.15% two CIC IIoT 2025 seeds would change.
- Table 11 judged with one yardstick: own risks / own budgets, and the class budgets at which CERTA was certified on the
  same calibration part (the previous table used budgets from the whole calibration part for the alternatives only).
- Table 3 wording: costs are means over seeds of per-seed medians (the caption said medians over seeds).
- Cross-fitting (A/B swap where A and B are exchangeable; K-fold inside B otherwise) evaluated as an extension; the
  pre-specified five-start procedure stays the headline procedure.
- Block and scenario re-splits on CIC IIoT 2025 to probe the i.i.d. assumption.
- * r3e-<ds>: identical score-guided query attack on decision tree, XGBoost, expert, CERTA efficient, CERTA secure
  (20 x 50 queries, same flows and random stream), free and realisable. Decision rule fixed before CICIoMT2024 and
  CICIoT2023 were seen (CIC IIoT 2025 had been seen): report paired differences to the expert for every tau; withdraw the
  claim "the cascade does not make the detector easier to evade" whatever the other datasets show.
- * rcf-<ds>: whole pipeline with label-conflicting vectors removed / kept with the majority label / kept as an own class,
  evaluated on unique vectors and on raw rows, same seeds and settings.
