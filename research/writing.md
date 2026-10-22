# Writing craft notes (for the manuscript)

## MDPI *IoT* requirements (from https://www.mdpi.com/journal/IoT/instructions)
- Word template: https://mdpi-res.com/files/word-templates/IoT-template.dot (user to save in Downloads).
- Abstract: ≤ ~200 words, ONE paragraph, structured without headings: background → methods →
  results → conclusions. Keywords: 3–10.
- Body: Introduction; Materials and Methods; Results; Discussion; Conclusions (optional).
- Back matter: Supplementary Materials, Author Contributions (CRediT), Funding, Data Availability
  Statement (mandatory), Acknowledgments, Conflicts of Interest, (Abbreviations), References.
- GenAI: must be disclosed in Materials and Methods (if used for text/data/graphics/design/analysis)
  and Acknowledgments ("During the preparation of this manuscript/study, the author(s) used [tool,
  version] for [purpose]. The authors have reviewed and edited the output and take full
  responsibility…"). GenAI cannot be an author. → leave to authors / draft accurate statement.
- References: numbered in order of first citation, [1], [1–3], [1,3], before punctuation; ACS-style
  entries: Author, A.A.; Author, B.B. Title. *Abbrev. J.* **Year**, *Vol*, pages. https://doi.org/...
- Figures: ≥600 dpi, PNG/JPEG/TIFF, RGB 8-bit, flattened, near first citation; numbered in order.
- Tables: every column has a heading; font ≥ 8 pt; built with Word "Table"; commas in numbers ≥5 digits
  (MDPI house style writes 10,000).
- Graphical abstract optional: ≥ 560 × 1100 px.

## Titles (evidence)
- Shorter titles associate with more citations at journal level (Letchford et al. 2015, R. Soc. Open
  Sci.); title brevity + colon positively predict FWCI (Dengler 2024); colon/dash help, question marks
  hurt (Migliorini et al. 2026, 97,806 articles); question/result-stating titles give no benefit
  (Milojević 2017); discipline norms dominate; optimal length ≈ 9–16 words driven by keyword
  discoverability (Deng et al. 2026).
- Plan: 10–16 words, noun-phrase form, optional "Name: descriptive subtitle", include the searchable
  terms editors/readers use: IoT, intrusion detection, lightweight/efficient, risk-controlled /
  guarantee, trustworthy. Avoid question titles, avoid unexplained acronyms (except IoT).

## Figures
- Rougier, Droettboom & Bourne 2014 (PLOS Comp Biol) ten rules: know audience; identify message;
  adapt to medium; captions not optional; don't trust defaults; use color effectively (color-blind
  safe); don't mislead; avoid chartjunk; message trumps beauty; right tool.
- NN architecture diagrams (Marshall, Freitas & Jay 2025, PLOS ONE 10.1371/journal.pone.0318800;
  diagrams following their framework got more citations): consistent abstraction level within a
  diagram; consistent colour meaning (state what colour encodes); conventional labels; explain symbols
  in caption; clear flow direction with visible start/end; show inputs and outputs; overview diagram +
  detailed component diagrams; labelled modules; readable horizontal text; concrete example input
  helps; keep it concise and mark what is core.
- Our figure plan: (1) system overview (train-time calibration path vs. run-time path, colour-coded);
  (2) detail of screener + router + expert with shapes and costs; (3) Pareto front (macro-F1 vs
  µs/flow, log-x) per dataset; (4) guarantee validation: realised risk vs. target ε with
  1−δ band; (5) deferral rate vs ε; (6) per-class recall heatmap; (7) drift/recalibration plot.
  Vector-like quality exported at 600 dpi; Okabe–Ito palette; same colour per method across figures.

## Tables
- booktabs rules: no vertical rules, no double rules, units in headers, leading zero (0.1),
  no ditto marks. Report mean ± std over seeds; bold = best, underline = second best; arrows ↑/↓ in
  header for direction; significance marks from paired tests (Wilcoxon / Friedman + Nemenyi/Holm).
- Table plan: datasets (rows, classes, features, dedup rate, split); related-work capability matrix
  (✓/✗: lightweight, multi-dataset, leakage-aware, efficiency measured, statistical guarantee, rare-
  class protection, code); main comparison (macro-F1, MCC, benign FPR, µs/flow, size KB, params,
  rank); ablation; guarantee validation.

## Algorithm box
- Input/Output (Require/Ensure), numbered lines, short comments, complexity line; matches notation in
  the method section exactly; one algorithm for calibration (offline) and one for inference (online).

## What reviewers punish in IDS papers (to pre-empt)
- Arp et al. (USENIX Sec 2022 / CACM 2024) pitfalls: sampling bias, label inaccuracy, data snooping,
  spurious correlations (shortcuts), biased parameter selection, inappropriate baselines, inappropriate
  metrics (accuracy on imbalanced data), base-rate fallacy, lab-only evaluation, wrong threat model.
- Aburomman et al. 2026 checklist: baseline parity and tuning budget reported; multiple seeds and
  variance; statistical tests; dataset quality (duplicates/overlap/label errors); code release.
- Leakage-aware protocol (Kim 2026 "Beyond Shortcuts"; Tolay 2026; Raj 2026; Roy 2026): canonicalize,
  drop identifiers/timestamps, split by unique vector (no vector in >1 split), fit preprocessing on
  train only, report macro-F1 + per-class F1, paired tests, multiple seeds.
- Sallam et al. 2026 (*IoT*): most IoT-IDS fail real-time/lightweight criteria; offline-only; no
  scalability tests → measure latency/throughput consistently, report deployment-relevant costs.

## Structure plan (research article)
1 Introduction (problem → why accuracy-only is insufficient → gap → contributions as bullets →
  roadmap); 2 Related Work (lightweight IoT IDS; cascades/early exit/reject option; uncertainty &
  conformal/risk control; evaluation pitfalls) + capability matrix table; 3 Materials and Methods
  (problem formulation & threat/deployment model; datasets & leakage-aware protocol; proposed
  architecture; certified calibration (theorem + algorithm); baselines; metrics & efficiency
  protocol; implementation); 4 Results (main comparison & Pareto; guarantee validation; per-class;
  ablations; drift & recalibration; efficiency deep-dive); 5 Discussion (why it works, deployment,
  limitations/threats to validity); 6 Conclusions; back matter.
