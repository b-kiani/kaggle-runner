import sys, re
sys.path.insert(0, '/home/claude/scripts')
from edit_lib import Doc

import pandas as pd
PERCLASS_ROWS = [['Dataset', 'Class', 'ε_k', 'Loss', 'Expert recall', 'With expert slow path', 'Deployed recall', 'LB']]
for _ds, _dn in (('ciciot2023', 'CICIoT2023'), ('ciciomt2024', 'CICIoMT2024'), ('ciciiot2025', 'CIC IIoT 2025')):
    _s = pd.read_csv(f'/home/claude/rev_existing/perclass_seedwise_{_ds}.csv')
    from scipy.stats import beta as _beta
    _K = _s.cls.nunique()
    _s['LB'] = [0.0 if k == 0 else _beta.ppf(0.05 / _K, k, n - k + 1) for k, n in zip(_s.succ_dep, _s.support)]
    _g = _s.groupby(['cls', 'name']).agg(e=('eps_k', 'median'), l=('loss_vs_expert', 'max'), re=('recall_expert', 'mean'),
                                         rs=('recall_refslow', 'mean'), rd=('recall_dep', 'mean'), lb=('LB', 'median')).reset_index()
    for i, x in _g.iterrows():
        PERCLASS_ROWS.append([_dn if i == 0 else '', x['name'], f"{100 * x.e:.1f}%", f"{100 * max(x.l, 0):.2f}%", f"{x.re:.3f}", f"{x.rs:.3f}",
                              f"{x.rd:.3f}", f"{x.lb:.3f}"])
SRC = '/home/claude/work/un/word/document.xml'
MARK = sys.argv[1] == 'marked'
OUT = sys.argv[2]
d = Doc(open(SRC, encoding='utf-8').read(), mark=MARK)
T = 'MDPI31text'; B = 'MDPI38bullet'; H2 = 'MDPI22heading2'

# ============================================================ title, abstract
d.replace('CERTA: Certified Fast Paths',
          'CERTA: Certified Fast Paths for Efficient IoT Intrusion Detection with Expert-Relative Per-Class Recall Guarantees')

d.replace('IoT gateways must inspect every flow',
    'IoT gateways must inspect every flow within a tight CPU budget, but cascaded and early-exit detectors choose their shortcuts heuristically, '
    'so an operator cannot bound what the shortcut costs in detection. We propose CERTA, whose fast path is a decision tree distilled from a '
    'gradient-boosted reference expert; Learn-then-Test with exact binomial tests certifies which tree leaves may answer alone. The guarantee is '
    'relative to the expert, not to ground truth: with probability at least 95% over the calibration data, the fast path disagrees with the expert '
    'on at most 1% of traffic, clears as benign at most 0.1% of all traffic that the expert flags, and loses at most a budgeted share of each '
    "class's expert-correct recall. That budget is 1% for classes with enough calibration flows and a larger, reported, data-determined value for "
    'small classes. Deferred flows go to a specialist that is evaluated empirically and not certified. On de-duplicated, vector-disjoint versions of '
    'CICIoT2023, CICIoMT2024 and CIC IIoT 2025[[ (and ToN-IoT outside the CIC ecosystem)]], CERTA answered 78–87% of flows on the fast path and '
    'matched the most accurate of ten ranked baselines in macro-F1 (within 0.003 on every dataset) at 2.7–6.4 µs per flow on one CPU thread '
    '(batch 1024; 142–154 µs at batch 1), 2.8–5.3 times less than its own expert. Across 1,000 re-splits per dataset, budgets were violated in at '
    'most 2.2% of cases (nominal 5%). The certificate offers no protection against adaptive attackers: benign exits are easily evaded in feature '
    'space, and a secure policy without benign exits limits evasion at a lower fast-path share on benign-heavy traffic.')

d.replace('Keywords:', '**Keywords:** Internet of Things; intrusion detection; risk control; Learn-then-Test; cascade inference; decision tree '
          'distillation; lightweight detection; distribution-free guarantees; edge computing; IoT security', new=False)

# ============================================================ introduction
d.replace('Distribution-free risk control offers the missing tool.',
    'Distribution-free risk control offers the missing tool. Learn-then-Test (LTT) turns the choice of a model\'s hyperparameter into a '
    'multiple-testing problem and certifies, with a user-chosen confidence, that a risk stays below a budget [20–22], and it has been used to '
    'calibrate early exits of vision and language networks [23–25]. These guarantees are marginal, however: a budget on the average disagreement '
    'says nothing about a class that makes up 0.1% of traffic. In IoT intrusion detection, the closest risk-controlled lightweight design we found '
    'applies split conformal prediction to a single pruned model and abstains on ambiguous flows [26]; it has no cheaper path, no per-class '
    'guarantee and no fallback expert. We adapt the marginal risk-controlled early-exit procedures of [24,25] to our setting as baselines '
    '(Section 4.9).')

d.replace('A certified fast path for IoT intrusion detection.',
    '**A certified fast path for IoT intrusion detection.** A decision tree distilled from a vector-leaf gradient-boosted reference expert answers '
    'the flows that reach a certified set of leaves. With probability at least $1-δ$, three risks defined relative to the expert hold at once: '
    'disagreement with the expert, traffic cleared as benign that the expert flags, and the expert-correct recall lost on every class, benign '
    'included. The per-class budgets bound what the shortcut may add to the expert\'s errors on each attack class, not only on average. They do not '
    'bound the expert\'s own errors, and for small classes they are only as tight as the calibration counts allow (Section 3.3).')

d.replace('A specialist slow path and two operating modes.',
    '**A specialist slow path and two operating modes.** Deferred flows go to a model trained only on the traffic the fast path defers (the cascade '
    'principle of Viola and Jones); it is evaluated empirically and is not covered by the certificate. A secure policy whose fast path never clears '
    'traffic as benign removes the benign shortcut as an evasion surface. Because the miss and disagreement risks need no labels, the fast path can '
    'be re-certified on recent unlabelled traffic.')

d.replace('A leakage-free, efficiency-aware benchmark.',
    '**A leakage-aware, efficiency-aware benchmark.** Three recent IoT verticals (consumer, medical, industrial) with de-duplicated, '
    'vector-disjoint and temporal splits[[, plus ToN-IoT from outside the CIC ecosystem]]; ten ranked baselines, five of them published in '
    '2024–2026, and TabPFN-v2 on a subsample, all timed on one CPU thread on the same machine[[ and on an ARM board]]; five seeds; per-class '
    'results; and 6,000 re-splits that check the guarantee empirically. We also report what the guarantee does not cover: the expert\'s own '
    'errors, the uncertified specialist, new capture sessions and adaptive attackers.')

d.replace('Section 2 reviews related work.',
    'Section 2 reviews related work. Section 3 formalises the problem, the certificate, its scope and the evaluation protocol. Section 4 reports '
    'detection, cost, guarantee validation, ablations, drift and evasion results, followed by per-class behaviour, cost-matched baselines, '
    'conservative certification baselines, base rates, capture shift, an evasion comparison and results outside the CIC ecosystem. Section 5 '
    'discusses implications and limitations, and Section 6 concludes.')

# ============================================================ related work
d.sub_in('Lightweight IoT detectors either compress', 'None of these bounds the detection cost of the shortcut, and none controls per-class recall.',
         'To our knowledge, none of these bounds the detection cost of the shortcut, and none controls per-class recall.')
d.insert_after('Lightweight IoT detectors either compress', [d.para(T,
    'Decision trees are also the model of choice for in-network classification on programmable data planes, because a tree maps to a short '
    'pipeline of match–action tables [75,76]. IIsy [77] runs a small model in the switch and a large model on a backend, the closest practical '
    'relative of CERTA\'s two paths; its routing, like that of the cascades above, follows model confidence and carries no guarantee. CERTA\'s '
    'certified exit set is a bit mask over the leaves of one tree, so it is compatible with such deployments (Section 5).')])

d.insert_after('Selective classification with guaranteed risk', [d.para(T,
    'Class-conditional (Mondrian) conformal prediction [67,37] calibrates separately within each class, the same idea as our per-class recall '
    'risks, but for prediction sets rather than for a shortcut to an expert. Learning to defer and the reject option [68–70] learn when a model '
    'should hand a decision to an expert or abstain; CERTA instead certifies, after training, which regions of a fixed cheap model may answer '
    'without the expert, and it does so with a finite-sample guarantee. Our p-values come from exact binomial tails, which are valid for a fixed '
    'sample; confidence sequences [71,72] remain valid under continuous monitoring and would suit the continual re-certification discussed in '
    'Section 5.')])

d.replace('Arp et al. [8,38] catalogue pitfalls',
    'Arp et al. [8,38] catalogue pitfalls of machine learning in security, including sampling bias, data snooping, spurious correlations, '
    'inappropriate baselines and metrics, and lab-only evaluation. Time-aware evaluation such as TESSERACT [73] shows that random splits overstate '
    'performance when the data evolve over time, and Transcend [74] uses conformal evaluation to detect drift without labels; we follow this advice '
    'with a temporal protocol and a capture-level split, and report where the guarantee does not transfer (Sections 4.5 and 4.11). '
    'Benchmark-specific problems include label and flow-construction errors in CICIDS2017 [7], identifier and capture-artefact shortcuts in IoT '
    'datasets [9], and the base-rate fallacy [18]. Much IoT intrusion-detection work uses N-BaIoT [78], Bot-IoT [79], ToN-IoT [80] and their '
    'NetFlow versions [81]; we use the more recent CIC datasets for the main study and add ToN-IoT to test generalisation outside the CIC '
    'ecosystem (Section 4.13). Tree ensembles remain hard to beat on tabular data [39,40], so credible baselines must include tuned gradient '
    'boosting, and efficiency claims must time every method under the same conditions. Our protocol (Section 3.7) follows these recommendations. '
    'Table 1 positions the closest prior work.')
d.replace('Table 1. Capabilities of the closest prior work.',
    '**Table 1.** Capabilities of the closest prior work, as reported in each paper (our reading; the prior methods were not re-evaluated on '
    'these criteria). ✓ = yes, ✗ = no, (✓) = partly. "Statistical guarantee" for CERTA is relative to the reference expert.')

# ============================================================ methods
d.insert_after('where  is the slow path (Section 3.5).', [d.para(T,
    'The guarantees of Section 3.4 are statements about natural traffic drawn from the calibration distribution. They give no protection against '
    'an adaptive attacker, whose effect we measure empirically in Sections 4.6 and 4.12.')])

d.insert_after(' is the share of traffic that the fast path clears as benign', [d.para(T,
    'Because $R_{miss}$ is a share of all traffic, its meaning depends on the base rate of attacks. If the expert flags a share $π_{A}$ of the '
    'traffic, the budget allows the fast path to clear up to $ε_{miss}/π_{A}$ of the flagged flows. In our attack-dominated benchmarks this is at '
    'most about 0.2% of flagged flows, but at a gateway where attacks make up 1% of traffic the same budget would allow 10%. The per-class risks '
    '$R_{k}$ do not have this problem: they are conditional on the class and bound the recall loss of each attack class however rare it is in the '
    'traffic. An operator with benign-dominated traffic should set $ε_{miss}$ in proportion to the expected attack share, or certify the '
    'conditional risk $R_{miss|A}(S)=Pr[𝓁(X)∈S, c(𝓁(X))=0 | f_{R}(X)≠0]$, which is also label-free and is tested in the same way with $n_{r}$ '
    'equal to the number of expert-flagged calibration flows (Section 4.10).')])

d.replace('A budget can only be certified if the calibration data contain enough flows',
    'A budget can only be certified if the testing split contains enough flows of the class. Each start is tested at level $α=δ/5$, '
    'and with $n_{k}$ class-$k$ flows zero observed losses certify a budget $ε$ only if $(1-ε)^{n_{k}}≤α$, so the smallest certifiable budget is '
    '$ε_{min}(n_{k})=1-(δ/5)^{1/n_{k}}$. Every risk, including $R_{k}$ for every class, is tested at every prefix, so a class whose budget lies '
    'below $ε_{min}(n_{k})$ would block certification of every prefix, however few class-$k$ flows the prefix contains. We therefore use '
    '$ε_{k}=\\max(ε_{rec}, 2ε_{min}(n_{k}))$: the operator\'s recall budget $ε_{rec}$ for every class with enough calibration flows (at least 919 '
    'testing flows with the settings below), and a data-determined, explicitly reported budget for the rest. With factor 1 a small class would sit '
    'exactly on the zero-loss boundary, so a single lossy flow of that class anywhere in the order would stop the test; factor 2 lets the fast path '
    'incur up to two losses on such a class and still pass, at twice the minimal budget; factors 3 and 4 tolerate five and eight to nine losses at '
    'three and four times the minimum (Table 12). The validity of the certificate does not depend on this choice, because $ε_{k}$ depends on the '
    'data only through $n_{k}$ (Proposition 1). The budgets used throughout are $δ=0.05$, $ε_{miss}=0.001$, $ε_{cons}=0.01$ and $ε_{rec}=0.01$.')

d.replace('Proposition 1. Suppose split B',
    '**Proposition 1.** Suppose the flows of split B are drawn i.i.d. from the deployment distribution, independently of $f_{R}$, $T$ and split A. '
    'Then, with probability at least $1-δ$ over split B, the exit set returned by Algorithm 1 satisfies $R_{miss}(S)≤ε_{miss}$, '
    '$R_{cons}(S)≤ε_{cons}$ and $R_{k}(S)≤ε_{k}$ for every class $k$ simultaneously.')

d.replace('Proof. (i)',
    '*Proof.* (i) For a binary loss with mean $R≥ε$, $Pr[Bin(n,R)≤m]≤Pr[Bin(n,ε)≤m]$, so each per-risk p-value is super-uniform under its null; '
    'the number of losses among $n$ i.i.d. flows is binomial, and conditionally on $n_{k}$ the class-$k$ flows of the testing split are i.i.d. '
    'draws from the class-conditional distribution. The budget $ε_{k}$ depends on the data only through $n_{k}$, so it is fixed under this '
    'conditioning. (ii) The maximum of valid p-values is valid for the union of the nulls. (iii) For a start learned on A, the order is fixed before '
    'B is seen; for a start learned on B1, it is independent of B2 because the halves are drawn uniformly at random. Fixed-sequence testing then '
    'controls the family-wise error rate of each start at $δ/5$, whether or not the risks are monotone in the prefix, and the Bonferroni bound over '
    'five starts gives family-wise error at most $δ$ over all tested hypotheses. (iv) On the event that no true null is rejected, which has '
    'probability at least $1-δ$, every certified prefix of every start satisfies all budgets, in particular the one selected after testing. An '
    'empty prefix satisfies them trivially. ∎')

i = d.replace('The guarantee concerns the fast path relative to',
    '**Scope of the guarantee.** The guarantee concerns the fast path relative to $f_{R}$. This is the quantity an operator can audit without '
    'ground truth, and it holds whatever the slow path is. It is narrower than detection performance, and we keep four levels apart throughout '
    'the paper:')
d.insert_after(i, [
    d.para(B, '**Certified, relative to the expert** (Proposition 1): the fast path\'s disagreement with $f_{R}$, the traffic it clears that $f_{R}$ '
              'flags, and its loss of expert-correct recall on every class, each within its budget with probability at least $1-δ$, for traffic '
              'drawn from the same distribution as split B.'),
    d.para(B, '**Certified for the whole detector only with the expert as slow path:** with $f_{D}=f_{R}$, the recall of every class $k$ is at '
              'least the expert\'s recall minus $ε_{k}$. This configuration is the first row of Table 6 and costs about 3.5–6.4 µs per flow '
              '(Section 4.1).'),
    d.para(B, '**Empirical only:** the deployed detector with the specialist $f_{D}$. We measure its accuracy and per-class recall on test data '
              '(Tables 3 and 9) and give exact simultaneous lower bounds on its per-class recall (Section 4.7), but the certificate does not '
              'cover it.'),
    d.para(B, '**Not covered:** the expert\'s own errors against ground truth, traffic from new capture sessions or networks unless the exit set is '
              're-certified there, and adaptive attackers.'),
    d.para(T, '**Extending the certificate to the whole pipeline.** Two extensions fit the same framework. First, the specialist can be brought '
              'under the certificate by training it before testing: if $f_{D}$ is trained on the flows deferred by an exit set chosen on split A '
              'alone, it is independent of split B, and the risks of the deployed detector, relative to $f_{R}$ or to the labels, can be tested on '
              'split B by the same fixed-sequence procedure, which does not require the risks to be monotone in $S$. The price is that the '
              'specialist is matched to the split-A exit set rather than to the certified one. Second, ground-truth statements are available '
              'without changing the training: on a held-out labelled split, simultaneous Clopper–Pearson bounds [44] give, with probability at '
              'least $1-δ$, a lower bound on the recall of every class of the deployed detector (Section 4.7). Such bounds are absolute but only as '
              'tight as the class counts allow, and they evaluate a fixed detector rather than select one.'),
])

d.insert_after('Benign exit leaves are an evasion surface', [d.para(T,
    'Label-free re-certification certifies agreement with the expert on recent traffic, not correctness. If the expert itself degrades, as on the '
    'capture-level split of Section 4.5, the fast path is certified to agree with a failing model. Attack traffic in the recent sample does not '
    'invalidate the test, because the label-free risks are defined on whatever traffic the sample contains, but it changes the traffic mix that the '
    'certificate refers to. An adversary able to inject traffic into the re-certification sample could shape that mix, so the sample should be drawn '
    'at random over time from traffic the operator controls.')])

d.replace('Three recent public IoT datasets were used',
    'Three recent public IoT datasets were used, one per vertical (Table 2). CICIoT2023 [47] covers 34 classes of attacks on 105 consumer IoT '
    'devices; CICIoMT2024 [48] covers 19 classes in a medical IoT testbed with Wi-Fi, MQTT and Bluetooth devices; CIC IIoT 2025 (DataSense) [49] '
    'provides per-device time windows of network and sensor statistics from an industrial testbed, labelled at technique level (35 attack '
    'techniques with port variants merged, plus benign). Edge-IIoTset [50] was audited and excluded: after its session identifiers are removed, '
    '14.2 million packets collapse to about 104,000 unique vectors, and several attack classes have no unambiguous vector left. All three come '
    'from the CIC ecosystem; to test generalisation beyond it, we add the network part of ToN-IoT [80] under the same protocol (Section 4.13).')

d.replace('The protocol addresses the pitfalls of Section 2.3',
    'The protocol addresses the pitfalls of Section 2.3 and is identical for every method. (1) Rows with non-finite values are dropped. '
    '(2) Identifier, timestamp and capture-artefact features are removed: in CICIoT2023 the feature IAT encodes capture time, and a single-feature '
    'tree on it alone reaches 0.861 macro-F1 over 34 classes; it is dropped from both CIC datasets, as are device names, MAC addresses, timestamps '
    'and list-valued address and port fields in CIC IIoT 2025. (3) Exact duplicates are merged and vectors that carry conflicting labels are '
    'removed, so each unique vector counts once; Section 4.10 also reports results weighted by how often each vector occurs in the raw capture. '
    '(4) Splits are vector-disjoint: no feature vector occurs in two splits, so duplicates cannot leak. Vector-disjoint random splits do not '
    'separate capture sessions, so we call the protocol leakage-aware rather than leakage-free; Section 4.5 shows the cost of a capture-level '
    'split. CICIoT2023 and CICIoMT2024 use a merged pool split into train, validation, calibration A, calibration B and test. CIC IIoT 2025 uses a '
    'temporal protocol: within each scenario, the earliest 65% of windows form the training pool (train, validation, A) and the latest 35% form the '
    'test pool, split at random into calibration B and test. Calibration B and test are therefore random halves of the same later-period pool, so '
    'the guarantee refers to that pool; consecutive windows of a scenario are correlated, and the guarantee does not extend to later traffic of the '
    'testbed without re-certification (Section 4.5). (5) All preprocessing is fitted on the training split. (6) Five seeds change the split, '
    'subsampling and model initialisation.')

d.replace('CERTA is compared with eleven baselines',
    'CERTA is compared with ten ranked baselines (Table 3) and with TabPFN-v2 on a shared subsample (Table 4). The classical references are '
    'XGBoost (one-vs-all, histogram trees) [41], LightGBM [51], CatBoost [52], random forest [53], a decision tree and a two-layer MLP, each '
    'early-stopped on the validation split where applicable. The recent methods are TabM, a parameter-efficient ensemble of MLPs with '
    'piecewise-linear embeddings (ICLR 2025) [54,55]; RealMLP with tuned defaults (NeurIPS 2024) [56]; TabPFN-v2, a tabular foundation model '
    '(Nature 2025) [57]; the early-exit DNN of Simioni et al. (ACM SAC 2025) [11], re-implemented for tabular flows as a two-exit network whose '
    'exit threshold is chosen by NSGA-II [17,58] on the validation split at the knee of the cost–error front; and the two-stage detector of Kuo and '
    'Wu (CMC 2026) [10], with mutual-information feature selection, a first-stage tree for the dominant DDoS (or, in CIC IIoT 2025, flood) family '
    'and a soft-voting ensemble of random forest, XGBoost and AdaBoost. The architectures and hyperparameters of both re-implementations are '
    'listed in Appendix Table A4. TabPFN-v2 cannot process test sets of this size within its context limits, so it is evaluated with a '
    '10,000-flow stratified context on a stratified test subsample (100 flows per class, three seeds) shared by all methods; it is not ranked. The '
    'reference expert alone (vector-leaf XGBoost) is reported for reference but is not a competitor, because it is a component of CERTA.')

d.insert_after('All methods use the same features, splits and class weighting', [d.para(T,
    'The ranked baselines use one default configuration each, whereas the expert\'s round budget and the specialist\'s variant and round cap were '
    'chosen on calibration split A. Section 4.8 therefore adds a cost-matched sweep in which the rounds, depth and learning rate of the boosting '
    'baselines and the size of the random forest are chosen on split A in the same way, together with compiled tree inference.')])

d.replace('Detection is measured by macro-F1 (primary)',
    'Detection is measured by macro-F1 (primary), the Matthews correlation coefficient, the benign false-positive rate, the attack miss rate and '
    'per-class recall on the de-duplicated test split. Efficiency is the median single-thread CPU time per flow at batch size 1024 (primary), the '
    'batch-1 latency, the cost on the natural traffic mix (test vectors drawn in proportion to how often they occur) and the serialised model size. '
    'All methods of a dataset and seed are timed in one process on one machine, interleaved over three rounds, with one thread (Intel Xeon 2.2 GHz '
    'or AMD EPYC 7B12 virtual CPUs on Kaggle); tree ensembles use their native single-thread predictors, and neural networks use PyTorch [59] on the '
    'CPU. RealMLP is timed through an architecture twin, because its inference cost depends only on the architecture. Costs exclude flow '
    'reconstruction and feature extraction, which are the same for every method. Because the five seeds of a dataset share the data and differ only '
    'in the split and initialisation, the 15 dataset–seed blocks are not independent, and the effective number of independent comparisons is '
    'closer to three. We therefore treat per-dataset means and standard deviations as the primary comparison and report per-dataset effect sizes as '
    'the macro-F1 difference to each baseline with a 95% paired bootstrap interval over test flows (1,000 resamples per seed, pooled over seeds). '
    'Average ranks with the Friedman test, Iman–Davenport correction, the Nemenyi critical difference [60] and Holm-corrected Wilcoxon tests [61] '
    'over the 15 blocks are reported as descriptive summaries only; their p-values overstate the evidence. The guarantee is validated by '
    're-splitting: the union of calibration B and test is split at random 200 times per seed into a calibration and an evaluation part, the exit '
    'set is certified on the former, and the realised risks are measured on the latter; the tree, the expert and the split-A statistics stay fixed, '
    'and the complete multi-start procedure is re-run on every calibration part with a new random half B1. The certificate allows violations in at most a share $δ$ of '
    're-splits. The re-splits are overlapping resamples of one finite pool per seed rather than independent replications, so they check the '
    'procedure under the resampling distribution, and violation rates driven by rare classes in small evaluation parts are noisy.')

d.replace('Experiments ran as Kaggle notebooks',
    'Experiments ran as Kaggle notebooks driven through the Kaggle API: GPU stages (NVIDIA T4) trained the GPU-capable models and the reference '
    'expert, screener, exit sets and specialists; CPU stages timed every method and ran the ablations, validation, sweeps, drift and evasion '
    'experiments. The software was Python 3.13, scikit-learn 1.6.1 [62], XGBoost 3.4.1, LightGBM 4.6.0, CatBoost 1.2.10, PyTorch 2.11, tabm 0.0.3, '
    'pytabkit (RealMLP), tabpfn 9.2.0 and pymoo 0.6.2. Design decisions were recorded in a dated design log before the corresponding results were '
    'seen, and every decision was made on calibration split A, never on test data. In one case a baseline was re-run after a fix: TabM failed on '
    'three CICIoT2023 seeds because a feature became constant after the quantile transform; the fix drops such columns, is a no-op for the other '
    'seeds, and those three TabM fits were re-run and timed in a separate CPU session (TabM is the slowest method either way, so no other rank is '
    'affected). The code, the split identifiers, the trained models and the design log are available at [[repository URL]].')

d.replace('During this study, the authors used Claude Opus 5.5',
    '[[During this study, the authors used Claude (Anthropic, San Francisco, CA, USA), a generative AI tool, to search and summarise the literature, '
    'to design and implement the experimental code, to run and analyse the experiments, and to draft and revise the manuscript text, under the '
    'direction of the authors. The authors reviewed, verified and edited all outputs and take full responsibility for the content. (Authors: '
    'please check that this matches how the tool was used.)]]')

# ============================================================ results 4.1
d.replace('Table 3. Macro-F1 (mean ± s.d. over five seeds)',
    '**Table 3.** Macro-F1 (mean ± s.d. over five seeds) and single-thread CPU cost (µs per flow, batch 1024, median over seeds) on the test splits, '
    'with average ranks over the 15 dataset–seed blocks (descriptive; the seeds of a dataset are not independent). Bold = best, underlined = second '
    'best among the eleven ranked methods (ten baselines and CERTA). All baselines use one default configuration; see Table 10 for cost-matched '
    'configurations.')

d.replace('Table 3 and Figure 2 summarise the comparison.',
    'Table 3 and Figure 2 summarise the comparison. On every dataset, CERTA\'s mean macro-F1 was within 0.003 of the best method: it was highest on '
    'CICIoMT2024 (0.8040, against 0.8039 for CatBoost and 0.8032 for XGBoost) and CIC IIoT 2025 (0.7877, against 0.781 for TabM and random '
    'forest), and third on CICIoT2023 (0.7347, against 0.7377 for TabM and 0.736 for XGBoost). These differences are small, and we read them as '
    'CERTA matching the most accurate baselines rather than beating them. The per-dataset effect sizes (Appendix Table A3) [[confirm after the '
    'bootstrap run: the 95% intervals for the difference to TabM, XGBoost and CatBoost include zero on every dataset]]. Over the 15 dataset–seed '
    'blocks, CERTA had the best average macro-F1 rank (1.73, ahead of TabM 2.80, XGBoost 2.87 and CatBoost 3.20; Figure 3). Because the seeds of a '
    'dataset are not independent (Section 3.9), we treat the Friedman, Nemenyi and Wilcoxon results as descriptive: under the Nemenyi critical '
    'difference (3.90 ranks), CERTA cannot be distinguished from TabM, XGBoost, CatBoost or random forest.')

d.replace('On cost, CERTA needed 6.37, 2.66 and 3.32',
    'On cost, CERTA needed 6.37, 2.66 and 3.32 µs per flow at batch 1024. Most of its distance to the boosting baselines comes from the choice of '
    'expert, not from the cascade: the vector-leaf expert alone (one multi-output tree per round) cost 17.9, 14.1 and 17.1 µs, already 39×, 14× and '
    '8× less than one-vs-all XGBoost (one tree per class per round) at similar macro-F1, and the certified cascade then cut the cost by a further '
    '2.8×, 5.3× and 5.2×. The default-configured baselines were not swept along the cost axis; Section 4.8 adds that sweep. At batch 1, which '
    'determines alert latency, per-call overheads dominate: CERTA took 154, 142 and 151 µs, against 488, 441 and 424 µs for its expert (about 3×) '
    'and 130–145 µs for a single decision tree (Appendix Table A1). At batch 1024, CERTA\'s average cost rank was 2.67, third of eleven after the '
    'decision tree (1.00) and the early-exit DNN (2.60); on the natural traffic mix it was 2.33, second after the decision tree. On CICIoT2023 the '
    'early-exit DNN (4.21 µs) and the MLP (6.08 µs) were cheaper, at macro-F1 0.699 and 0.707. Among the eleven default-configured methods, CERTA '
    'lies on the cost–accuracy front on every dataset (Figure 2), and no method to its left on the front comes within 0.028 macro-F1 of it.')

d.replace('Where CERTA was more accurate than its reference expert',
    'Where CERTA was more accurate than its reference expert (CICIoT2023 and CIC IIoT 2025), the gain came from the specialist. With the reference '
    'expert as the slow path, macro-F1 changed by −0.0008, −0.0006 and −0.0001 relative to the expert alone (the certified fast path is almost '
    'lossless), whereas the specialist added +0.0055, +0.0002 and +0.0041. On the deferred test flows, the specialist was correct on 62.3%, 67.1% '
    'and 42.6% versus the expert\'s 62.0%, 68.4% and 41.1%. On CICIoMT2024 and CIC IIoT 2025 the specialist also stopped earlier than the expert '
    '(about 200 boosting rounds), which lowered the detector\'s cost from 3.48 to 2.66 and from 5.50 to 3.32 µs per flow; on CICIoT2023 it used its '
    'full budget of 300 rounds and cost about the same as the expert. Absolute detection quality on CICIoT2023 is low: every method falsely flagged '
    'about a fifth of the benign test flows (Appendix Table A1), a rate no gateway could deploy. It is shared by all methods, so it is a property of '
    'the de-duplicated benchmark rather than of any one method, and CERTA inherits it from its expert. Section 4.10 quantifies how much of the gap '
    'to the accuracies usually published for these datasets comes from de-duplication and leakage removal, and Section 4.7 reports per-class '
    'recall.')

d.replace('Figure 3. Critical-difference diagram',
    '**Figure 3.** Critical-difference diagram of macro-F1 ranks over the 15 dataset–seed blocks (Nemenyi CD at α = 0.05). Thick bars join '
    'methods whose average ranks differ by less than the critical difference. Descriptive only: the blocks are three datasets × five seeds that are '
    'not independent, so the nominal Friedman p-value (6.5 × 10⁻²¹) overstates the evidence.')

d.replace('On the shared subsample (Table 4)',
    'On the shared subsample (Table 4), TabPFN-v2 was competitive on CICIoMT2024 but below CERTA on CICIoT2023 and CIC IIoT 2025. Because it was '
    'evaluated on at most 100 flows per class and three seeds, its numbers are not comparable with Table 3, and it is not ranked. It needs a GPU '
    'and a context of training flows for every prediction, so it is not a candidate for a gateway\'s CPU.')

# ============================================================ 4.2
d.insert_after('Table 5 and Figure 4 answer this question empirically.', [d.para(T,
    'The procedure is conservative, and the price is visible in the fast-path share. With 20,000 calibration flows, where no re-split violated a '
    'budget, CERTA answered 6.9 and 6.8 percentage points fewer flows than the uncertified rule on CICIoT2023 and CICIoMT2024; with all '
    'calibration flows the gap shrank to 2.1 and 3.8 points. The plug-in rule is a deliberately naive reference without any confidence correction, and in Table 5 it is judged '
    'against the nominal 1% recall budget for every class, whereas CERTA is judged against its data-determined budgets; Section 4.9 compares CERTA '
    'with conservative alternatives and with the plug-in rule under CERTA\'s budgets. On CIC IIoT 2025 the fast-path share hardly changed between 20,000 and all '
    'calibration flows (78.5% and 78.3%). There, 20,000 flows are already 78% of the calibration set, so the two settings differ by only about '
    '5,600 flows, and the per-class budgets, which depend on $n_{k}$, barely move; the 0.2-point difference is far inside the seed-to-seed spread '
    '(±2.3 points) and reflects which leaves a random subsample favours, not a loss from more data. On the two larger datasets, 20,000 flows are '
    'under 10% of the calibration set, so the full set supports tighter tests and a larger share.')])

d.replace('On the test splits, the realised recall loss of the fast path stayed',
    'On the test splits, we compared each class\'s realised risk $R_{k}$ (expert-correct class-$k$ flows that the fast path gets wrong) with its '
    'certified budget: 1 of the 445 class–seed pairs exceeded it (MQTT-DoS-Connect_Flood on CICIoMT2024, seed 2: 1.14% against 1%), which is '
    'consistent with a certificate that may fail with probability 5%. Measured as the net change in class recall relative to the expert, which '
    'Figure 5 shows, no pair exceeded its budget. The budgets themselves depend on the calibration data: 27 of 34 CICIoT2023 classes and 16 of 19 '
    'CICIoMT2024 classes were certified at the operator\'s 1% recall budget (the largest budgets were 4.8% and 7.3%), but in CIC IIoT 2025, whose '
    'calibration split holds about 25,000 windows for 36 classes, only the benign class was. There, 12 of the 35 attack classes received budgets '
    'above 5%, 11 above 10%, and one a budget of 100% (Figure 5): for such classes the certificate says nothing useful. "Every class has a budget" '
    'therefore does not mean "every class is protected": small classes can only be protected as tightly as their calibration counts allow, and '
    'CERTA reports these budgets instead of hiding them in an average (Table 9, Appendix Table A2).')

# ============================================================ 4.5 / 4.6 additions
d.insert_after('In CIC IIoT 2025, the training and calibration-A data come from the earlier part', [d.para(T,
    'The main CIC IIoT 2025 result (79.4%) is certified on labelled calibration data from the test period. An operator would rarely have such '
    'labels, so the realistic configurations are the certificate from the earlier period (74.5%, with per-class protection) or label-free '
    're-certification on recent traffic (82.2%, without it). To see how the guarantee ages, we also split the later period of every scenario '
    'chronologically into three equal parts and certified on the first part, with and without labels, evaluating on the second and the third '
    '[[result: realised disagreement, miss and maximum per-class recall loss in parts 2 and 3, and whether any budget was exceeded; Appendix Table '
    'A5]]. Because consecutive windows are correlated, this chronological evaluation is the relevant one for a deployed gateway, whereas the '
    'random B/test split of the main protocol is optimistic.')])

d.sub_in('CICIoMT2024 also ships an official capture-level split',
         'the shortcut is only as good as the expert it is certified against.',
         'the shortcut is only as good as the expert it is certified against. Section 4.11 analyses which classes fail under this split and why.')

d.insert_after('Benign exit leaves are axis-aligned boxes', [d.para(T,
    'The headline fast-path shares and costs of Table 3 belong to the efficient policy, which is the evadable one; where an adaptive attacker is '
    'expected, the secure-policy numbers of Table 8 and Table 6 apply. The certificate gives no protection against such an attacker. Section 4.12 '
    'compares this evasion with that of a standalone decision tree, one-vs-all XGBoost and the reference expert under the same perturbation '
    'budget, and repeats the attack with perturbations restricted to what an attacker can change in real traffic.')])

# ============================================================ NEW SECTIONS 4.7 - 4.13
TBD = '[[–]]'
new = []
h = lambda s: d.para(H2, s)
p = lambda s: d.para(T, s)
W9 = 9467

# 4.7 per-class
new += [h('4.7. Per-Class Behaviour and End-to-End Recall Bounds'),
        p('Table 9 summarises the per-class budgets and the absolute per-class recall; Appendix Table A2 lists every class. For each class we '
          'report the number of calibration-B flows, the certified budget $ε_{k}$, the realised recall loss of the fast path relative to the '
          'expert, the recall against ground truth of the expert, of CERTA with the expert as slow path and of the deployed CERTA, and a '
          'simultaneous 95% lower bound on the deployed recall from exact Clopper–Pearson intervals with a Bonferroni correction over the classes '
          'of a dataset (test split, pooled over seeds). The lower bound is a ground-truth statement about the deployed detector, including the '
          'uncertified specialist, but it evaluates a fixed detector and is only as tight as the test counts allow.'),
        p('On CICIoT2023 and CICIoMT2024 the operator\'s budget applied to most classes and no budget exceeded 7.3%; on CIC IIoT 2025 the median '
          'budget was 3.4% and 11 classes had budgets above 10%. The weakest protection falls on the classes that the expert itself misses: eight '
          'CICIoT2023 classes (web attacks, backdoor upload, ping sweep and dictionary brute force), two CICIoMT2024 reconnaissance classes and nine '
          'CIC IIoT 2025 host-discovery, scanning and injection classes have expert recall below 0.5. The deployed detector\'s lowest recalls (0.08 '
          'for Uploading_Attack, 0.24 for Recon-OS_Scan and 0.25 for port-scan, with simultaneous lower bounds of 0.03, 0.21 and 0.19) are those '
          'classes, and they are as low for the expert. The largest realised fast-path loss relative to the expert was 0.8%, 1.1% and 11.8% of a '
          'class\'s flows, the last on a CIC IIoT 2025 class within its data-determined budget. Where the expert misses a class, the certificate '
          'cannot help: it bounds only what the fast path adds to the expert\'s errors.'),
        d.caption('**Table 9.** Per-class budgets and recall against ground truth (test splits, five seeds). Budgets are medians over seeds; recall is '
                  'the mean over seeds; LB = median over seeds of the simultaneous 95% Clopper–Pearson lower bound on the recall of the deployed '
                  'detector (Bonferroni over the classes of a dataset).'),
        d.table([1700, 800, 950, 950, 950, 1050, 1300, 1767], [
            ['Dataset', 'Classes', 'ε_k = 1%', 'ε_k > 5%', 'ε_k > 10%', 'Median ε_k', 'Classes with expert recall < 0.5', 'Lowest deployed recall (LB)'],
            ['CICIoT2023', '34', '27', '0', '0', '1.0%', '8', 'Uploading_Attack 0.080 (0.033)'],
            ['CICIoMT2024', '19', '16', '1', '0', '1.0%', '2', 'Recon-OS_Scan 0.235 (0.210)'],
            ['CIC IIoT 2025', '36', '1', '12', '11', '3.4%', '9', 'port-scan 0.245 (0.188)'],
            ['[[ToN-IoT]]', TBD, TBD, TBD, TBD, TBD, TBD, TBD]], center=True),
        d.footer('Budgets come from calibration split B of each seed. CIC IIoT 2025: only the benign class reached the 1% budget; the largest budget '
                 'was 100%.')]

# 4.8 cost-matched
new += [h('4.8. Cost-Matched Baselines, Throughput and Edge Hardware'),
        p('The baselines of Table 3 use one default configuration each. To separate what the cascade contributes from what the choice of '
          'configuration contributes, we swept one-vs-all XGBoost, vector-leaf XGBoost, LightGBM and CatBoost over 25–400 rounds, depth 4–8 and '
          'learning rate 0.1–0.3, and random forests over 25–200 trees and depth 8–30, selecting by calibration-A macro-F1 as for CERTA\'s expert. '
          'The best LightGBM configuration was also timed with compiled inference (Treelite [84]). Table 10 reports, for each family, the cheapest configuration '
          'within 0.005 calibration-A macro-F1 of CERTA and the configuration with the best calibration-A macro-F1 among those that cost no more '
          'than CERTA, each evaluated on the test split. [[Fill: cost ratio of CERTA to the '
          'cheapest configuration within 0.005 macro-F1; whether any configuration reaches CERTA\'s macro-F1 at its cost.]]'),
        p('Throughput. At 6.37 µs per flow, one core classifies about 157,000 flows per second, against about 56,000 for the expert alone and 1,400 '
          'for default one-vs-all XGBoost. Flow reconstruction and feature extraction are excluded from all costs; they are the same for every '
          'method and usually dominate at a gateway, so these figures bound the classification share of the CPU budget, not the gateway\'s total '
          'throughput. At 1,400 flows per second per core, default XGBoost already serves a small home gateway; the cost reduction matters for '
          'gateways that aggregate many devices, for flood traffic, where flow rates spike precisely when detection is needed, and for energy use.'),
        p('Edge hardware. We repeated the timing on [[ARM board, e.g., Raspberry Pi 5 (Cortex-A76, 2.4 GHz, 8 GB) and/or AWS Graviton]] with one '
          'thread, measuring batch-1 and batch-1024 cost, CPU utilisation at a fixed offered load of [[N]] flows per second, and peak resident '
          'memory (Table 10). [[Fill: relative order of methods on ARM versus x86; CERTA\'s ARM cost; memory.]]'),
        d.caption('**Table 10.** Cost-matched configurations and edge-hardware measurements (seed 0). Macro-F1 on the test split; costs in µs per '
                  'flow on one thread; RSS = peak resident memory of the inference process.'),
        d.table([1450, 2117, 900, 1000, 1000, 1000, 1000, 1000], [
            ['Dataset', 'Method (configuration)', 'Macro-F1', 'x86 b=1024', 'x86 b=1', 'ARM b=1024', 'ARM b=1', 'RSS (MB)'],
            ['CICIoT2023', 'CERTA', '0.735', '6.37', '154', TBD, TBD, TBD],
            ['', 'Reference expert alone', '0.730', '17.9', '488', TBD, TBD, TBD],
            ['', 'Cheapest boosting within 0.005 of CERTA ' + TBD, TBD, TBD, TBD, TBD, TBD, TBD],
            ['', 'Best boosting at ≤ CERTA cost ' + TBD, TBD, TBD, TBD, TBD, TBD, TBD],
            ['', 'Compiled LightGBM (Treelite) ' + TBD, TBD, TBD, TBD, TBD, TBD, TBD],
            ['CICIoMT2024', 'CERTA', '0.804', '2.66', '142', TBD, TBD, TBD],
            ['', 'Cheapest boosting within 0.005 of CERTA ' + TBD, TBD, TBD, TBD, TBD, TBD, TBD],
            ['CIC IIoT 2025', 'CERTA', '0.788', '3.32', '151', TBD, TBD, TBD],
            ['', 'Cheapest boosting within 0.005 of CERTA ' + TBD, TBD, TBD, TBD, TBD, TBD, TBD]], center=True, left_cols=(0, 1)),
        d.footer('x86 values for CERTA and the expert are the medians of Table 3 and Appendix Table A1. Full sweep in the supplementary material.')]

# 4.9 conservative baselines + budget rule
new += [h('4.9. Conservative Certification Baselines and Budget-Rule Sensitivity'),
        p('The uncertified plug-in rule of Table 5 shows what happens without any correction. Table 11 compares CERTA with corrected alternatives on '
          'the same tree, re-split protocol and budgets: a plug-in rule with a Hoeffding margin on a single order; a Bonferroni (union) bound over '
          'all prefixes of a single order with exact binomial p-values; per-leaf admission, where a leaf is admitted if the Clopper–Pearson upper '
          'bound of each of its conditional loss rates is within budget, with a union bound over leaves and risks; and adaptations of '
          'risk-controlled early exiting [24] (one order by leaf confidence, marginal disagreement risk only, fixed-sequence LTT) and of '
          'compute-adaptive risk control [25] (several orderings, marginal risk). The last two control only marginal risks, so they are reported '
          'with the per-class violations they incur. Conformal risk control [35] bounds the expected risk over calibration draws rather than the risk '
          'with high probability, so it targets a weaker guarantee than the one checked here and is not included. [[Fill: share and violations; expected pattern: union bounds and per-leaf admission are '
          'valid but certify fewer flows, marginal methods certify more but violate per-class budgets.]]'),
        d.caption('**Table 11.** Certification procedures on the same tree (all calibration flows; 1,000 re-splits per dataset). Share = mean '
                  'fast-path share (%); Viol. = re-splits in which any certified risk, or any per-class recall budget, was exceeded.'),
        d.table([2867, 1100, 1100, 1100, 1100, 1100, 1100], [
            ['Procedure', ('CICIoT2023', 2), ('CICIoMT2024', 2), ('CIC IIoT 2025', 2)],
            ['', 'Share', 'Viol.', 'Share', 'Viol.', 'Share', 'Viol.'],
            ['Plug-in, nominal 1% budgets (Table 5)', '79.9', '512', '90.5', '482', '57.6', '241'],
            ['Plug-in, CERTA\'s data-determined budgets', TBD, TBD, TBD, TBD, TBD, TBD],
            ['Plug-in with Hoeffding margin', TBD, TBD, TBD, TBD, TBD, TBD],
            ['Union bound over prefixes, one order', TBD, TBD, TBD, TBD, TBD, TBD],
            ['Per-leaf Clopper–Pearson admission', TBD, TBD, TBD, TBD, TBD, TBD],
            ['Marginal LTT, one order (after [24])', TBD, TBD, TBD, TBD, TBD, TBD],
            ['Marginal LTT, several orders (after [25])', TBD, TBD, TBD, TBD, TBD, TBD],
            ['CERTA (multi-start LTT)', '77.8', '22', '86.7', '15', '78.3', '1']], header_rows=2, center=True),
        d.footer('Marginal procedures do not test the per-class risks; their violations are counted against the same per-class budgets as CERTA\'s.'),
        p('Table 12 makes the budget rule of Section 3.3 concrete. For a class with $n_{k}$ testing flows it lists the smallest budget that zero '
          'losses can certify at the per-start level $δ/5$, and, for factors $c$ = 1, 2, 3 and 4, the resulting budget and the number of losses '
          'that the fast path may incur on the class and still pass. Factor 1 sits on the zero-loss boundary, so one lossy flow of a small class '
          'blocks the test; factor 2 tolerates two losses; factors 3 and 4 tolerate five and eight to nine losses at looser budgets. The last rows '
          'give the empirical effect on CIC IIoT 2025, where most classes are small [[fill from r_factor]].'),
        d.caption('**Table 12.** Budget rule $ε_{k}=\\max(ε_{rec}, c·ε_{min}(n_{k}))$ with $ε_{min}(n_{k})=1-(δ/5)^{1/n_{k}}$, $δ$ = 0.05, '
                  '$ε_{rec}$ = 1%, tested at level $δ/5$. Each cell gives $ε_{k}$ and, in parentheses, the largest number of observed losses that '
                  'still passes; 0* = exactly on the zero-loss boundary (passes only up to floating-point rounding).'),
        d.table([1250, 1400, 1700, 1700, 1700, 1717], [
            ['n_k', 'ε_min at δ/5', 'c = 1', 'c = 2 (used)', 'c = 3', 'c = 4'],
            ['50', '8.80%', '8.80% (0*)', '17.6% (2)', '26.4% (5)', '35.2% (9)'],
            ['100', '4.50%', '4.50% (0*)', '9.00% (2)', '13.5% (5)', '18.0% (9)'],
            ['200', '2.28%', '2.28% (0)', '4.55% (2)', '6.83% (5)', '9.11% (8)'],
            ['300', '1.52%', '1.52% (0)', '3.05% (2)', '4.57% (5)', '6.09% (8)'],
            ['500', '0.92%', '1.00% (0)', '1.83% (2)', '2.75% (5)', '3.67% (8)'],
            ['1,000', '0.46%', '1.00% (2)', '1.00% (2)', '1.38% (5)', '1.84% (8)'],
            ['2,000', '0.23%', '1.00% (9)', '1.00% (9)', '1.00% (9)', '1.00% (9)'],
            ['n_k for ε_rec to apply', '', '459', '919', '1,380', '1,840'],
            ['CIC IIoT 2025: share / classes at 1%', '', TBD, '79.4% / 1', TBD, TBD],
            ['Re-split violations (CIC IIoT 2025)', '', TBD, '0.1%', TBD, TBD]], center=True)]

# 4.10 base rates and natural traffic
new += [h('4.10. Base Rates, Natural Traffic and the Gap to Published Accuracies'),
        p('Our benchmarks are attack-dominated. To see what the marginal miss budget means at a gateway where attacks are rare, we resampled each '
          'test pool to attack shares of 10%, 1% and 0.1% by subsampling attack flows (stratified by class) and measured the share of attack '
          'flows that each policy clears as benign (Table 13). Because $R_{miss}$ is marginal, its budget translates into a conditional clearance '
          'bound of $ε_{miss}/π_{A}$, which becomes vacuous at low attack shares; the conditional risk $R_{miss|A}$ of Section 3.3 keeps the bound '
          'fixed, at the cost of the fast-path share shown in the last column. [[Fill the realised columns.]]'),
        d.caption('**Table 13.** Attack clearance under benign-dominated traffic (CIC IIoT 2025 / CICIoT2023 / CICIoMT2024, seed-pooled). '
                  'Implied bound = largest share of expert-flagged flows the marginal budget $ε_{miss}$ = 0.1% allows the fast path to clear.'),
        d.table([1300, 1500, 1700, 1700, 1700, 1567], [
            ['Attack share π_A', 'Implied bound ε_miss/π_A', 'Realised clearance, efficient', 'Realised clearance, secure', 'Fast-path share, efficient',
             'Fast-path share with R_miss|A ≤ 1%'],
            ['as in benchmark', '≤ 0.2%', TBD, '0', TBD, TBD],
            ['10%', '1%', TBD, '0', TBD, TBD],
            ['1%', '10%', TBD, '0', TBD, TBD],
            ['0.1%', '100% (vacuous)', TBD, '0', TBD, TBD]], center=True),
        d.footer('The secure policy has no benign exits, so its fast path clears nothing ($R_{miss}$ ≡ 0); flows it defers are judged by the slow path.'),
        p('De-duplication changes what is measured: in the raw captures, frequent flow types dominate, whereas our test splits count each unique '
          'vector once. Weighting the test vectors by their raw multiplicity (natural traffic), CERTA\'s macro-F1 was 0.731, 0.818 and 0.788 (expert '
          '0.726, 0.818 and 0.784; XGBoost 0.732, 0.817 and 0.779; CatBoost 0.730, 0.818 and 0.778), so the comparison does not change. The fast path '
          'answered 86.1%, 91.9% and 79.5% of natural traffic, more than of the de-duplicated test split (77.8%, 86.9% and 79.4%), because frequent '
          'flow types exit more often; the certificate itself refers to the de-duplicated distribution. Table 14 quantifies how much of the gap between our macro-F1 values '
          'and the 95–99% accuracies commonly published for these datasets comes from the protocol. [[Fill: share of the gap explained by '
          'duplicates and IAT.]]'),
        d.caption('**Table 14.** Accuracy / macro-F1 of the reference-expert configuration under progressively stricter protocols (seed 0).'),
        d.table([3467, 2000, 2000, 2000], [
            ['Protocol', 'CICIoT2023', 'CICIoMT2024', 'CIC IIoT 2025'],
            ['Raw rows, random row split, all features', TBD, TBD, TBD],
            ['… without IAT / identifiers', TBD, TBD, TBD],
            ['… with duplicates and label conflicts removed', TBD, TBD, TBD],
            ['… vector-disjoint splits (this paper)', '[[–]] / 0.730', '[[–]] / 0.804', '[[–]] / 0.784']], center=True)]

# 4.11 capture shift
new += [h('4.11. What Fails Under Capture Shift'),
        p('Table 15 breaks the CICIoMT2024 capture-level result down by class (three seeds). The failure is concentrated. The expert labelled every '
          'benign test flow from the new sessions as an attack (benign recall 0.98 on the random split, 0.00 on the capture split), and the four '
          'MQTT connect and publish floods fell from 0.82–0.94 to 0.00–0.06. TCP/IP DoS and DDoS floods, port scans and malformed MQTT data kept '
          'recalls of 0.66–0.97. The classes that fail are those whose windows reflect the session-level behaviour of particular devices and '
          'brokers, whereas the classes that survive are defined by protocol mechanics; a model that has learned session-specific rates and sizes '
          'does not transfer to new sessions.'),
        p('The certificate behaved as designed, and its limits are visible. Certified on calibration data from the test sessions, it answered '
          '47.0% of flows within its budgets and matched the expert (macro-F1 0.393 against 0.390). Certified on the training sessions instead, '
          'the guarantee did not transfer: on the new sessions the realised disagreement was 1.19% on average against a 1% budget for the labelled '
          'certificate, and 6.4% (up to 8.6%) for the label-free one. Label-free re-certification on the new sessions restored the budgets (54% '
          'of flows, disagreement 0.95%), but it certified agreement with an expert whose macro-F1 was 0.39, the limitation of Section 3.6.'),
        d.caption('**Table 15.** CICIoMT2024 per-class recall under the random (vector-disjoint) and the capture-level split (mean over seeds 0–2), '
                  'for the reference expert and the deployed CERTA. Classes with the largest drops, and the classes that transferred.'),
        d.table([2867, 1650, 1650, 1650, 1650], [
            ['Class', 'Expert, random', 'Expert, capture', 'CERTA, random', 'CERTA, capture'],
            ['Benign', '0.982', '0.000', '0.982', '0.000'],
            ['MQTT-DDoS-Connect_Flood', '0.942', '0.026', '0.940', '0.009'],
            ['MQTT-DoS-Connect_Flood', '0.880', '0.000', '0.874', '0.000'],
            ['MQTT-DoS-Publish_Flood', '0.837', '0.031', '0.836', '0.068'],
            ['MQTT-DDoS-Publish_Flood', '0.823', '0.061', '0.818', '0.094'],
            ['TCP_IP-DoS-ICMP', '0.865', '0.416', '0.860', '0.418'],
            ['TCP_IP-DDoS-SYN', '0.809', '0.795', '0.806', '0.797'],
            ['Recon-Port_Scan', '0.928', '0.966', '0.929', '0.959'],
            ['MQTT-Malformed_Data', '0.753', '0.804', '0.754', '0.801'],
            ['Macro-F1', '0.806', '0.390', '0.805', '0.393']], center=True)]

# 4.12 evasion comparison
new += [h('4.12. Evasion Comparison and Realisable Perturbations'),
        p('Table 8 has no point of comparison, so Table 16 repeats the attack against a standalone decision tree, default one-vs-all XGBoost and the '
          'reference expert. For the trees (the standalone tree and CERTA\'s fast path) the attack is the exact projection onto the nearest benign '
          'leaf. For the ensembles it is a score-guided random search with the same per-feature bound $τ$ and up to 1,000 queries per flow; because it is '
          'weaker than an exact projection, lower evasion of the ensembles partly reflects the attack, not only the model. Perturbations are then '
          'restricted to what an attacker can change in real traffic: only timing, size and rate features may move, sizes and durations may only '
          'grow (padding, delay), protocol and flag indicators are fixed because the attack needs them, and derived statistics such as variance, '
          'covariance and magnitude are left unchanged [63,64,82,83]. This keeps perturbations small but can leave a window internally inconsistent, '
          'so the restricted attack approximates problem-space evasion rather than reproducing it. [[Fill: whether the cascade is more evadable than the standalone tree and the ensembles, and '
          'how much realisability constraints reduce evasion.]]'),
        d.caption('**Table 16.** Share of attack flows labelled benign under white-box evasion (2,000 attack flows per seed, five seeds), '
                  'unconstrained feature space (τ = 0.5 / τ = 2) and realisable perturbations (τ = 2).'),
        d.table([2467, 1000, 1000, 1000, 1000, 1000, 1000, 1000], [
            ['Model', ('CICIoT2023', 2), ('CICIoMT2024', 2), ('CIC IIoT 2025', 2), ''],
            ['', 'τ 0.5 / 2', 'Realis.', 'τ 0.5 / 2', 'Realis.', 'τ 0.5 / 2', 'Realis.', ''],
            ['Decision tree (standalone)', TBD, TBD, TBD, TBD, TBD, TBD, ''],
            ['XGBoost, one-vs-all', TBD, TBD, TBD, TBD, TBD, TBD, ''],
            ['Reference expert', TBD, TBD, TBD, TBD, TBD, TBD, ''],
            ['CERTA, efficient', '17.3 / 24.6', TBD, '47.2 / 95.3', TBD, '100 / 100', TBD, ''],
            ['CERTA, secure', '7.7 / 8.2', TBD, '10.7 / 11.4', TBD, '30.3 / 30.8', TBD, '']], header_rows=2, center=True)]

# 4.13 non-CIC
new += [h('4.13. Generalisation Beyond the CIC Ecosystem'),
        p('All three main datasets come from the Canadian Institute for Cybersecurity and share its capture tools and feature extractors. We '
          'therefore ran the full protocol on the network part of ToN-IoT [80], collected by a different group on a different testbed with a '
          'different feature extractor: identifiers (addresses, ports, timestamps) removed, duplicates merged, conflicting vectors removed, '
          'vector-disjoint splits, five seeds, and the same budgets. Table 17 reports the results. [[Fill: macro-F1 of CERTA and the strongest '
          'baselines; fast-path share; violations in 1,000 re-splits; cost.]]'),
        d.caption('**Table 17.** ToN-IoT (network) under the leakage-aware protocol (mean ± s.d. over five seeds).'),
        d.table([2667, 1700, 1700, 1700, 1700], [
            ['Method', 'Macro-F1', 'µs/flow (b=1024)', 'Fast-path share', 'Violations / 1,000'],
            ['CERTA', TBD, TBD, TBD, TBD],
            ['Reference expert alone', TBD, TBD, '—', '—'],
            ['XGBoost', TBD, TBD, '—', '—'],
            ['CatBoost', TBD, TBD, '—', '—'],
            ['Random forest', TBD, TBD, '—', '—'],
            ['Early-exit DNN', TBD, TBD, '—', '—'],
            ['Decision tree', TBD, TBD, '—', '—']], center=True)]

idx = d.find('5. Discussion')
d.items[idx:idx] = new

# ============================================================ discussion
d.replace('Why it works.',
    '**Why it works.** Under a leakage-aware protocol, most IoT traffic is easy: floods and scans of a given type produce regular windows that a '
    'tree separates in a few comparisons. The difficulty sits in a minority of flows. CERTA turns this into speed without trusting a threshold: '
    'distillation makes the tree\'s leaves pure with respect to the expert, the certificate admits exactly the leaves whose disagreement can be '
    'bounded, and the specialist concentrates model capacity on what remains. The specialist is also why CERTA is slightly more accurate than its '
    'own expert on two of the three datasets: on the deferred flows it is trained for the hard decision boundaries, such as DoS versus DDoS '
    'variants of the same flood, instead of spending rounds on traffic the tree already handles.')

d.replace('What the guarantee buys an operator.',
    '**What the guarantee buys an operator.** The certificate turns three questions an operator cannot otherwise answer into configuration: how '
    'often may the shortcut disagree with the expert, how much attack traffic may it clear that the expert would flag, and how much expert-correct '
    'recall may it cost each class. It does not tell the operator how good the expert is; that needs labelled evaluation such as the recall bounds '
    'of Section 4.7. The validation experiment shows why the certificate matters: an uncertified rule with the same tree and order violated the '
    'budgets in a quarter to half of the re-splits. When the data are too few to support a budget, the procedure says so, by certifying nothing or '
    'by reporting a looser class budget, instead of silently degrading.')

d.replace('Efficiency in context.',
    '**Efficiency in context.** CERTA is not the cheapest detector: an unpruned decision tree is 3–7× cheaper but ranks joint last of eleven on '
    'macro-F1, and on CICIoT2023 the early-exit DNN and the MLP were cheaper. Of CERTA\'s advantage over default one-vs-all XGBoost, the larger '
    'part comes from its vector-leaf expert and a factor of 2.8–5.3 from the certified cascade; against cost-matched boosting configurations '
    '(Table 10) the advantage is [[Fill]]. At batch 1, per-call overheads dominate and CERTA is about 3× faster than its expert and close to a '
    'single tree. The CICIoT2023 cost is dominated by the specialist: about one flow in five is deferred, and the specialist\'s 300 rounds over 34 '
    'classes are the most expensive part. Its round cap was fixed on calibration data before the final runs; a smaller specialist would trade '
    'accuracy for cost along the front of Figure 2.')

d.replace('Deployment. The fast path is a depth-30 tree',
    '**Deployment.** The fast path is a depth-30 tree with about 18,700, 8,500 and 2,500 leaves (CICIoT2023, CICIoMT2024, CIC IIoT 2025), of '
    'which about 1,300, 1,700 and 160 are exit leaves; serialised, it takes 12, 3.5 and 1.6 MB. The full detector takes 34, 12 and 11 MB, '
    'dominated by the specialist (Appendix Table A1), against under 1 MB for the MLP and the early-exit network. The 25 largest exit leaves '
    'alone answer 57%, 41% and 70% of the test flows with a median of 13, 12 and 7 conditions per rule, so the rules that carry most of the '
    'traffic can be audited by hand; the long tail of exit leaves can realistically be audited only through summaries by class and feature. The exit set is a bit mask that can '
    'be replaced without retraining, and the tree maps to the match–action pipelines of programmable data planes [75–77]. The slow path runs only '
    'for a fifth or less of the flows on the gateway or can be offloaded. Re-certification needs the reference expert\'s outputs on a few thousand '
    'to 20,000 recent flows, which a gateway can collect during normal operation.')

d.insert_after('Deployment. The fast path', [d.para(T,
    '**Relation to prior results.** Our absolute scores (macro-F1 0.73–0.80, about 22% benign false positives on CICIoT2023) are far below the '
    '95–99% accuracies commonly published for these datasets. Table 14 attributes [[Fill: X]] of that gap to duplicates, the IAT shortcut and '
    'label conflicts; the rest reflects the difficulty of fine-grained classes (for example DoS versus DDoS variants) once those are removed. The '
    'marginal risk-controlled early exits of [24,25] correspond to our ablation without per-class risks, which certified 82–93% of flows but lost '
    '3–6 times more macro-F1 than the full certificate (Table 6), and to the marginal procedures of Table 11, which violate per-class budgets. The '
    'detector of Zhao and Zhan [26] abstains on grouped CICIoT2023 classes without de-duplication, so its abstention rate is not comparable with '
    'our fast-path share. The accuracies reported for the early-exit and two-stage detectors [10,11] were obtained on other datasets or protocols; '
    'under ours their re-implementations reached 0.70–0.76 macro-F1, in line with the other neural and ensemble baselines. The two-stage '
    'detector\'s 16.95% benign false-positive rate on CIC IIoT 2025 suggests that a first stage built around a dominant DDoS family transfers '
    'poorly to a dataset in which floods are not dominant; we report it as re-implemented, without further adaptation.')], kind='p')

d.replace('Limitations. (i)',
    '**Limitations.** (i) The guarantee assumes that calibration and deployment flows are i.i.d. draws from one distribution. In our benchmarks '
    'this distribution is a de-duplicated benchmark pool, in which each unique vector counts once, resampled within one capture; it is not natural '
    'traffic and not new sessions or networks. The guarantee does not survive arbitrary drift; the remedy is re-certification, which we evaluated '
    'on one temporal protocol and one capture-level split; drift adaptation of the models themselves [65] and cross-network generalisation [66] are '
    'complementary. (ii) The guarantee is relative to the reference expert. It bounds what the shortcut adds to the expert\'s errors, not the '
    'expert\'s own errors, and the capture split of CICIoMT2024 shows that the expert itself can fail to generalise. (iii) The specialist slow path '
    'is evaluated empirically and is not covered by the certificate; with the reference expert as the slow path, the per-class recall statement '
    'applies to the whole detector, at the cost shown in Table 3\'s reference row. (iv) Per-class budgets are only as tight as the class counts in '
    'the calibration data allow, and on CIC IIoT 2025 they are loose for every attack class. (v) The miss budget is a share of all traffic, so on '
    'benign-dominated traffic it must be scaled to the attack share or replaced by its conditional version (Section 4.10). (vi) The certificate '
    'gives no protection against adaptive attackers; the efficient policy is easily evaded in feature space, and our evasion analysis is in feature '
    'space with realisability constraints, not in the problem space of actual packets. (vii) Costs exclude flow reconstruction and feature '
    'extraction, and were measured on cloud virtual CPUs[[ and one ARM board]], not on a deployed gateway under load. (viii) Absolute detection '
    'quality on CICIoT2023 is not deployable for any method (about 22% benign false positives). (ix) The three main datasets share one ecosystem; '
    'ToN-IoT[[ (Section 4.13)]] is a first step beyond it.')

d.replace('CERTA makes the shortcut in a cascaded IoT intrusion detector auditable.',
    'CERTA makes the shortcut in a cascaded IoT intrusion detector auditable. A decision tree distilled from a gradient-boosted expert answers '
    'most flows, and Learn-then-Test certifies which tree leaves may do so: with probability at least 95%, the shortcut disagrees with the expert, '
    'clears attack traffic the expert would flag, and costs each class expert-correct recall only within stated budgets. The guarantee is relative '
    'to the expert, not to ground truth, and the specialist that handles deferred flows is not covered by it; with the expert as slow path, the '
    'per-class statement holds for the whole detector. Per-class budgets are only as tight as the calibration counts allow, and were loose for '
    'every attack class of CIC IIoT 2025. On three leakage-aware IoT benchmarks[[ and one dataset outside the CIC ecosystem]], CERTA matched the '
    'most accurate baselines in macro-F1, answered 78–87% of flows on the fast path at a few microseconds per flow, and its budgets held in '
    'thousands of re-splits where an uncertified rule failed in a quarter to half of them. Two limits matter most in practice: the efficient '
    'policy is easily evaded by an adaptive attacker, against which the certificate offers no protection, and no method, CERTA included, '
    'generalised to new capture sessions, where re-certification can preserve agreement with the expert but not the expert\'s accuracy. Future '
    'work will study certified slow paths, certified re-calibration under continuous drift with confidence sequences, and problem-space evasion.')

# ============================================================ back matter
d.replace('Data Availability Statement:',
    '**Data Availability Statement:** The datasets analysed in this study are publicly available: CICIoT2023, CICIoMT2024 and CIC IIoT 2025 '
    '(DataSense) from the Canadian Institute for Cybersecurity, University of New Brunswick, ToN-IoT from the University of New South Wales, and '
    'their public Kaggle mirrors. The code, split identifiers, trained models and the design log are available at [[repository URL]].')
d.replace('Acknowledgments:',
    '**Acknowledgments:** [[During the preparation of this study, the authors used Claude (Anthropic, San Francisco, CA, USA) for literature '
    'search, experimental design and code, analysis and drafting of the text, as described in Section 3.10. The authors have reviewed and edited '
    'the output and take full responsibility for the content of this publication. (Authors: please check.)]]')
d.insert_after('Conflicts of Interest:', [d.para('MDPI62backmatter',
    '**Supplementary Materials:** Table S1: per-class budgets, realised recall losses and recall bounds for every class, dataset and seed; '
    'Table S2: full cost-matched sweep of the baselines.')])

# ============================================================ appendix
d.sub_in('Table 9. Additional test metrics', 'Table 9.', 'Table A1.')
app = d.find('Size of CERTA = screener')
d.items[app + 1:app + 1] = [
    d.caption('**Table A2.** Per-class budgets and recall (five seeds). ε_k = certified budget (median over seeds); Loss = largest realised '
              'fast-path recall loss relative to the expert over seeds (share of the class\'s test flows); recall = mean over seeds for the expert, '
              'CERTA with the expert as slow path, and the deployed CERTA; LB = median over seeds of the simultaneous 95% Clopper–Pearson lower bound '
              'on the deployed recall (Bonferroni over classes).'),
    d.table([1350, 2617, 800, 800, 950, 950, 950, 1050], PERCLASS_ROWS, center=True, left_cols=(0, 1), sz=14),
    d.caption('**Table A3.** Per-dataset effect sizes: macro-F1 difference CERTA − baseline with 95% paired bootstrap interval (five seeds '
              'pooled).'),
    d.table([2467, 2333, 2333, 2334], [
        ['Baseline', 'CICIoT2023', 'CICIoMT2024', 'CIC IIoT 2025'],
        ['TabM', TBD, TBD, TBD], ['XGBoost', TBD, TBD, TBD], ['CatBoost', TBD, TBD, TBD], ['Random forest', TBD, TBD, TBD]], center=True),
    d.caption('**Table A4.** Re-implemented baselines.'),
    d.table([2267, 7200], [
        ['Method', 'Architecture and hyperparameters'],
        ['Early-exit DNN [11]', 'Quantile-normalised inputs; block 1 = Linear(d, 64)+ReLU with exit 1 = Linear(64, K); block 2 = two '
                                'Linear(256)+ReLU+Dropout(0.1) layers with exit 2 = Linear(256, K); joint cross-entropy loss over both exits; '
                                'AdamW (lr 10⁻³, weight decay 10⁻⁴), batch 1024, at most 100 epochs, early stopping on validation macro-F1 '
                                '(patience 8). Exit-1 confidence threshold chosen by NSGA-II (population 40, 30 generations) on the validation '
                                'split with objectives normalised cost and 1 − macro-F1; operating point = knee of the front (closest to the '
                                'utopia point); no reject option.'],
        ['Two-stage DT→ensemble [10]', 'Mutual-information feature selection (top 20 features, estimated on at most 200,000 training flows); '
                                       'stage 1 = unpruned decision tree that recognises each DDoS sub-type (CICIoT2023, CICIoMT2024) or each '
                                       'flood class (CIC IIoT 2025, which has no DDoS label) and an "other" label; stage 2 = soft-voting '
                                       'ensemble of random forest (100 trees), XGBoost (200 rounds, depth 8, lr 0.1) and AdaBoost (100 '
                                       'estimators) over the remaining classes.']], center=True, left_cols=(0, 1)),
    d.caption('**Table A5.** CIC IIoT 2025, chronological evaluation within the later period (certify on part 1, evaluate on parts 2 and 3).'),
    d.table([2867, 1650, 1650, 1650, 1650], [
        ['Exit policy', 'Fast path %', 'Miss (‰)', 'Disagreement (%)', 'Max. class recall loss'],
        ['Certified on part 1 (labels), part 2', TBD, TBD, TBD, TBD],
        ['Certified on part 1 (labels), part 3', TBD, TBD, TBD, TBD],
        ['Certified on part 1 (label-free), part 2', TBD, TBD, TBD, '—'],
        ['Certified on part 1 (label-free), part 3', TBD, TBD, TBD, '—']], center=True),
]

d.replace('Figure 5. Realised per-class recall loss',
    '**Figure 5.** Realised net per-class recall loss of the certified fast path relative to the reference expert on the test splits (expert '
    'recall minus the recall of CERTA with the expert as slow path), against the certified budget $ε_{k}$ of that class (one point per class and '
    'seed). Points below the dashed line respect the budget; negative values are recall gains. Measured instead as the risk $R_{k}$, which counts '
    'only losses, 1 of 445 points exceeds its budget (Section 4.2).')

# ============================================================ references (append; renumbered afterwards)
NEWREFS = [
 'Vovk, V.; Gammerman, A.; Shafer, G. Algorithmic Learning in a Random World, 2nd ed.; Springer: Cham, Switzerland, 2022. https://doi.org/10.1007/978-3-031-06649-8',
 'Chow, C.K. On optimum recognition error and reject tradeoff. IEEE Trans. Inf. Theory 1970, 16, 41–46. https://doi.org/10.1109/TIT.1970.1054406',
 'Madras, D.; Pitassi, T.; Zemel, R. Predict Responsibly: Improving Fairness and Accuracy by Learning to Defer. In Advances in Neural Information Processing Systems 31; Curran Associates: Red Hook, NY, USA, 2018.',
 'Mozannar, H.; Sontag, D. Consistent Estimators for Learning to Defer to an Expert. In Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119; 2020; pp. 7076–7087.',
 'Howard, S.R.; Ramdas, A.; McAuliffe, J.; Sekhon, J. Time-uniform, nonparametric, nonasymptotic confidence sequences. Ann. Stat. 2021, 49, 1055–1080. https://doi.org/10.1214/20-AOS1991',
 'Waudby-Smith, I.; Ramdas, A. Estimating means of bounded random variables by betting. J. R. Stat. Soc. Ser. B Stat. Methodol. 2024, 86, 1–27. https://doi.org/10.1093/jrsssb/qkad009',
 'Pendlebury, F.; Pierazzi, F.; Jordaney, R.; Kinder, J.; Cavallaro, L. TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time. In Proceedings of the 28th USENIX Security Symposium, Santa Clara, CA, USA, 2019; pp. 729–746.',
 'Jordaney, R.; Sharad, K.; Dash, S.K.; Wang, Z.; Papini, D.; Nouretdinov, I.; Cavallaro, L. Transcend: Detecting Concept Drift in Malware Classification Models. In Proceedings of the 26th USENIX Security Symposium, Vancouver, BC, Canada, 2017; pp. 625–642.',
 'Xiong, Z.; Zilberman, N. Do Switches Dream of Machine Learning? Toward In-Network Classification. In Proceedings of the 18th ACM Workshop on Hot Topics in Networks (HotNets); 2019; pp. 25–33. https://doi.org/10.1145/3365609.3365864',
 'Busse-Grawitz, C.; Meier, R.; Dietmüller, A.; Bühler, T.; Vanbever, L. pForest: In-Network Inference with Random Forests. arXiv 2019, arXiv:1909.05680.',
 'Zheng, C.; Xiong, Z.; Bui, T.T.; Kaupmees, S.; Bensoussane, R.; Bernabeu, A.; Vargaftik, S.; Ben-Itzhak, Y.; Zilberman, N. IIsy: Hybrid In-Network Classification Using Programmable Switches. IEEE/ACM Trans. Netw. 2024, 32, 2555–2570.',
 'Meidan, Y.; Bohadana, M.; Mathov, Y.; Mirsky, Y.; Shabtai, A.; Breitenbacher, D.; Elovici, Y. N-BaIoT—Network-Based Detection of IoT Botnet Attacks Using Deep Autoencoders. IEEE Pervasive Comput. 2018, 17, 12–22. https://doi.org/10.1109/MPRV.2018.03367731',
 'Koroniotis, N.; Moustafa, N.; Sitnikova, E.; Turnbull, B. Towards the development of realistic botnet dataset in the Internet of Things for network forensic analytics: Bot-IoT dataset. Future Gener. Comput. Syst. 2019, 100, 779–796. https://doi.org/10.1016/j.future.2019.05.041',
 'Moustafa, N. A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets. Sustain. Cities Soc. 2021, 72, 102994. https://doi.org/10.1016/j.scs.2021.102994',
 'Sarhan, M.; Layeghy, S.; Portmann, M. Towards a Standard Feature Set for Network Intrusion Detection System Datasets. Mob. Netw. Appl. 2022, 27, 357–370. https://doi.org/10.1007/s11036-021-01843-0',
 'Pierazzi, F.; Pendlebury, F.; Cortellazzi, J.; Cavallaro, L. Intriguing Properties of Adversarial ML Attacks in the Problem Space. In 2020 IEEE Symposium on Security and Privacy (SP); 2020; pp. 1332–1349. https://doi.org/10.1109/SP40000.2020.00073',
 'Apruzzese, G.; Andreolini, M.; Ferretti, L.; Marchetti, M.; Colajanni, M. Modeling Realistic Adversarial Attacks against Network Intrusion Detection Systems. Digit. Threats Res. Pract. 2022, 3, 1–19. https://doi.org/10.1145/3469659',
 'Cho, H.; Li, M. Treelite: Toolbox for Decision Tree Deployment. In Proceedings of the Conference on Systems and Machine Learning (SysML), Stanford, CA, USA, 2018.',
]
# numbers 67..84 in order above; 82=Pierazzi,83=Apruzzese,84=Treelite
last_ref = d.find('Apruzzese, G.; Laskov, P.')
d.items[last_ref + 1:last_ref + 1] = [d.para('MDPI81references', r) for r in NEWREFS]

open(OUT, 'w', encoding='utf-8').write(d.xml())
print('ok', len(d.items))
