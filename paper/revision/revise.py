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
    'relative to the expert, not to ground truth: with probability at least 95%, the fast path disagrees with the expert on at most 1% of '
    "traffic, clears as benign at most 0.1% of traffic that the expert flags, and loses at most a budgeted share of each class's expert-correct "
    'recall. Deferred flows go to a specialist that is evaluated empirically and not certified. The recall budget is 1% for classes with enough '
    'calibration flows and larger for small ones; it exceeded 10% for 11 of the 36 classes of CIC IIoT 2025. On de-duplicated, vector-disjoint '
    'versions of CICIoT2023, CICIoMT2024 and CIC IIoT 2025, CERTA answered 78–87% of flows on the fast path and matched, but did not exceed, the '
    'most accurate of ten baselines in macro-F1 (within 0.003) at 2.7–6.4 µs per flow on one CPU thread (142–154 µs at batch 1), 2–4 times less '
    'than cost-matched tuned boosting; results were similar on ToN-IoT. Budgets were violated in at most 2.2% of 1,000 re-splits per dataset '
    '(nominal 5%). The certificate offers no protection against adaptive attackers: benign exits are easily evaded, and a secure policy without '
    'benign exits limits evasion at the same macro-F1 but answers only 34–85% of flows on the fast path, and far fewer on benign-dominated '
    'traffic. No method, CERTA included, generalised to new capture sessions.')

d.replace('Keywords:', '**Keywords:** Internet of Things; intrusion detection; risk control; Learn-then-Test; cascade inference; decision tree '
          'distillation; lightweight detection; distribution-free guarantees; edge computing; IoT security', new=False)
d.sub_in('Keywords:', 'IoT security', 'IoT security; resilient infrastructure; smart cities; energy efficiency; Sustainable Development Goals')

# ============================================================ introduction
d.sub_in('Network intrusion detection at IoT gateways', 'and how much energy the gateway consumes.', 'and how much energy the gateway consumes. Cheap and auditable detection at the gateway therefore serves the UN Sustainable Development Goals [90] on resilient infrastructure and industrial innovation (SDG 9), on smart cities and the basic services they deliver, including connected healthcare (SDG 11), and on energy efficiency (SDG 7).')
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
    'vector-disjoint and temporal splits, plus ToN-IoT from outside the CIC ecosystem; ten ranked baselines, five of them published in '
    '2024–2026, TabPFN-v2 on a subsample and a cost-matched sweep of tuned boosting, all timed on one CPU thread on the same machine; five '
    'seeds; per-class results; and 6,000 re-splits that check the guarantee empirically. We also report what the guarantee does not cover: the expert\'s own '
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
    'certified exit set is a bit mask over the leaves of one tree, so it is compatible with such deployments (Section 5).'),
    d.para(T, 'Recent IoT detectors pursue the same accuracy–cost balance by other means: boosted ensembles of classical learners [85], federated '
    'training for resource-constrained medical and 6G edge networks [86,87], optimiser-tuned deep feature extractors for cloud–IoT traffic [88] and '
    'lightweight deep models for edge computing [89]. These works report average accuracy and cost; none certifies which inputs may take a cheap path. '
    'Closer in spirit, expiring robust order-statistic support sets adaptive rate thresholds for authenticated MQTT publishers with a guarantee that '
    'a bounded number of false-normal analyst reviews cannot raise a client\'s cutoff beyond its largest genuinely normal count, under delayed and '
    'unreliable reviews [84]. It bounds one threshold per client against corrupted labels, whereas CERTA bounds the routing of a multi-class '
    'detector relative to an expert; both avoid relying on timely ground truth, which motivates our label-free re-certification (Section 4.5).')])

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
    'affected). The code, the split identifiers, the trained models and the design log are available at https://github.com/b-kiani/kaggle-runner (branch revision-r1; results in branch results).')

d.replace('During this study, the authors used Claude Opus 5.5',
    'During this study, the authors used Claude (Anthropic, San Francisco, CA, USA), a generative AI tool, to search and summarise the literature, '
    'to design and implement the experimental code, to run and analyse the experiments, and to draft and revise the manuscript text, under the '
    'direction of the authors. The authors reviewed, verified and edited all outputs and take full responsibility for the content.')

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
    'CERTA matching the most accurate baselines rather than beating them. The per-dataset effect sizes (Appendix Table A3) show the same: on CICIoMT2024 '
    'the differences to XGBoost and CatBoost were +0.0008 and +0.0001 with 95% intervals that included zero in every seed, and on CIC IIoT 2025 '
    'CERTA was ahead of XGBoost, CatBoost, TabM and random forest by 0.006–0.009, with intervals that excluded zero in two to five of the five '
    'seeds C23_bootsent. Over the 15 dataset–seed '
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
    '(Appendix Table A5). With labels, the certificate from the first third held in the later thirds of every seed: the fast path '
    'answered 77.9% and 77.0% of flows, and the realised disagreement rose only from 0.24% to 0.27% and 0.35%. Without labels, the '
    'disagreement rose from 0.66% to 0.78% and 0.89%, and the budget was exceeded in the last third for two of the five seeds. Because consecutive windows are correlated, this chronological evaluation is the relevant one for a deployed gateway, whereas the '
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
            ['ToN-IoT', '10', '6', '2', '1', '1.0%', '0', 'mitm 0.774']], center=True),
        d.footer('Budgets come from calibration split B of each seed. CIC IIoT 2025: only the benign class reached the 1% budget; the largest budget '
                 'was 100%.')]

# 4.8 cost-matched
new += [h('4.8. Cost-Matched Baselines and Throughput'),
        p('The baselines of Table 3 use one default configuration each. To separate what the cascade contributes from what the configuration '
          'contributes, we trained, for seed 0 of each dataset, 132 configurations: one-vs-all and vector-leaf XGBoost, LightGBM and CatBoost with '
          '25–400 rounds, depth 4, 6 or 8 and learning rate 0.1 or 0.3, and random forests with 25–100 trees and depth 12, 20 or unlimited. All '
          'configurations, CERTA and its expert were then timed together in one interleaved single-thread benchmark on the CPU of one machine '
          '(Intel Xeon 2.0 GHz virtual CPU; absolute costs are therefore lower than in Table 3, which used other machines, but the ratios are '
          'comparable). Table 10 reports, per dataset, the cheapest configuration whose test macro-F1 is within 0.005 of CERTA\'s, and the most '
          'accurate configuration that costs no more than CERTA. Selecting on the test split favours the baselines, so the comparison is '
          'conservative for CERTA.'),
        p('Tuning narrows the gap but does not close it. The cheapest configurations within 0.005 macro-F1 of CERTA were all boosting models with '
          'vector or few-class leaves, and they cost 4.2×, 2.6× and 2.0× more than CERTA at batch 1024 (17.2, 5.3 and 5.2 µs against 4.1, 2.0 '
          'and 2.6 µs). At CERTA\'s cost or less, the best configurations were 0.031, 0.025 and 0.018 macro-F1 below it. One tuned baseline was '
          'more accurate than CERTA: on CIC IIoT 2025, a random forest with 100 trees of depth 20 reached 0.793 against 0.787, at 12 times the '
          'cost. At batch 1, CERTA took 117–158 µs against 383–485 µs for the cheapest boosting configurations within 0.005 macro-F1 and '
          '425–482 µs for its expert. The cost advantage of CERTA over tuned boosting is therefore a factor of 2–4, not the 41–110 of the '
          'default comparison, and it comes with matched rather than superior accuracy.'),
        d.caption('**Table 10.** Cost-matched configurations (seed 0; single-thread CPU cost in µs per flow on one machine, Intel Xeon 2.0 GHz).'),
        d.table([1450, 3317, 1100, 1300, 1300, 1000], [
            ['Dataset', 'Method (configuration)', 'Macro-F1', 'µs, batch 1024', 'µs, batch 1', 'Cost vs CERTA'],
            ['CICIoT2023', 'CERTA', '0.734', '4.07', '158', '1.0×'],
            ['', 'Reference expert (vector-leaf XGBoost)', '0.729', '12.75', '425', '3.1×'],
            ['', 'Cheapest within 0.005: vector-leaf XGBoost, 400 rounds, depth 8, lr 0.3', '0.732', '17.23', '485', '4.2×'],
            ['', 'Best at ≤ CERTA cost: CatBoost, 200 rounds, depth 6, lr 0.3', '0.703', '3.91', '248', '1.0×'],
            ['', 'Most accurate: one-vs-all XGBoost, 400 rounds, depth 8, lr 0.1', '0.735', '386.75', '4,066', '95×'],
            ['CICIoMT2024', 'CERTA', '0.806', '2.04', '117', '1.0×'],
            ['', 'Reference expert (vector-leaf XGBoost)', '0.807', '11.20', '454', '5.5×'],
            ['', 'Cheapest within 0.005: CatBoost, 400 rounds, depth 8, lr 0.3', '0.802', '5.30', '241', '2.6×'],
            ['', 'Best at ≤ CERTA cost: CatBoost, 100 rounds, depth 6, lr 0.3', '0.781', '1.87', '211', '0.9×'],
            ['', 'Most accurate: one-vs-all XGBoost, 400 rounds, depth 8, lr 0.1', '0.807', '131.9', '1,646', '65×'],
            ['CIC IIoT 2025', 'CERTA', '0.787', '2.59', '128', '1.0×'],
            ['', 'Reference expert (vector-leaf XGBoost)', '0.781', '13.43', '482', '5.2×'],
            ['', 'Cheapest within 0.005: vector-leaf XGBoost, 200 rounds, depth 6, lr 0.3', '0.783', '5.22', '383', '2.0×'],
            ['', 'Best at ≤ CERTA cost: vector-leaf XGBoost, 50 rounds, depth 6, lr 0.3', '0.769', '2.09', '268', '0.8×'],
            ['', 'Most accurate: random forest, 100 trees, depth 20', '0.793', '30.38', '5,716', '12×']], center=True, left_cols=(0, 1)),
        d.footer('Macro-F1 on the test split of seed 0. The full sweep (132 configurations per dataset) is in Supplementary Table S2.'),
        p('Throughput and hardware. At 6.37 µs per flow (Table 3), one core classifies about 157,000 flows per second, against about 56,000 for the '
          'expert alone and 1,400 for default one-vs-all XGBoost. Flow reconstruction and feature extraction are excluded from all costs; they are '
          'the same for every method and usually dominate at a gateway, so these figures bound the classification share of the CPU budget, not the '
          'gateway\'s total throughput. At 1,400 flows per second per core, default XGBoost already serves a small home gateway; the reduction '
          'matters for gateways that aggregate many devices, for flood traffic, when flow rates peak exactly when detection is needed, and for '
          'energy use. All timings were made on x86 cloud virtual CPUs. We could not time the methods on ARM gateway hardware, so how the '
          'relative costs transfer to ARM cores, and what CPU share and memory a deployed gateway would need, remain open; the measurement script '
          'for ARM boards is included in the released code.')]

# 4.9 conservative baselines + budget rule
new += [h('4.9. Conservative Certification Baselines and Budget-Rule Sensitivity'),
        p('The uncertified plug-in rule of Table 5 shows what happens without any correction. Table 11 compares CERTA with corrected alternatives on '
          'the same tree, the same re-splits as Table 5 and, unless stated otherwise, the same data-determined per-class budgets: a plug-in rule '
          'with a Hoeffding margin on a single order; a Bonferroni (union) bound over all prefixes of a single order with exact binomial '
          'p-values; per-leaf admission, where a leaf is admitted if the Clopper–Pearson upper bound of each of its conditional loss rates is '
          'within budget, with a union bound over leaves and risks; and adaptations of risk-controlled early exiting [24] (one confidence order, '
          'marginal disagreement risk only) and of compute-adaptive risk control [25] (several orders, marginal miss and disagreement risks). '
          'Every procedure is judged against the same budgets; conformal risk control [35] bounds the expected risk over calibration draws rather '
          'than the risk with high probability, a weaker guarantee than the one checked here, and is not included.'),
        p('The corrected procedures certified almost nothing: the single-order procedures certified no leaf, and per-leaf admission certified 14.0% of '
          'the flows of CICIoT2023, whose largest leaves hold enough flows, and none elsewhere. A Hoeffding margin of √(ln(1/δ)/2n) exceeds the 0.1% miss budget '
          'for any calibration set smaller than about 1.5 million flows; a union bound over thousands of prefixes, or over leaves and risks, '
          'raises the zero-loss threshold of small classes above their data-determined budgets; and per-leaf admission would need tens of '
          'thousands of flows in each leaf to bound its miss rate at 0.1%. At budgets that its own test level can reach, the union bound certified '
          '74.8%, 85.7% and 77.3% of the flows without a violation, with median per-class budgets of 1.0%, 1.0% and 4.0% (CERTA: 77.8%, 86.9% '
          'and 79.4% at 1.0%, 1.0% and 3.4%; Table 11), so most of CERTA\'s advantage over it lies in the tighter budgets of small classes. The marginal procedures certified more '
          'flows than CERTA (82–93%) but exceeded a per-class budget in 75–100% of the re-splits, which is why CERTA tests the class-conditional '
          'risks. Fixed-sequence testing on a learned order, the multi-start Bonferroni split and the feasibility pass are what let CERTA certify '
          '78–87% of flows at per-class budgets that hold.'),
        d.caption('**Table 11.** Certification procedures on the same tree (all calibration flows; 200 re-splits per seed, five seeds). Share = mean '
                  'fast-path share (%); Viol. = % of re-splits in which any certified risk or any per-class recall budget was exceeded, judged '
                  'against CERTA\'s data-determined budgets unless stated otherwise.'),
        d.table([2867, 1100, 1100, 1100, 1100, 1100, 1100], [
            ['Procedure', ('CICIoT2023', 2), ('CICIoMT2024', 2), ('CIC IIoT 2025', 2)],
            ['', 'Share', 'Viol.', 'Share', 'Viol.', 'Share', 'Viol.'],
            ['Plug-in, nominal 1% budgets', 'C23_pn_s', 'C23_pn_v', '90.5', '47.4', '57.6', '0.6'],
            ['Plug-in, CERTA\'s budgets', 'C23_pd_s', 'C23_pd_v', '91.0', '48.0', '79.7', '46.5'],
            ['Plug-in with Hoeffding margin', 'C23_ho_s', 'C23_ho_v', '0.0', '0.0', '0.0', '0.0'],
            ['Union bound over prefixes, one order', 'C23_un_s', 'C23_un_v', '0.0', '0.0', '0.0', '0.0'],
            ['Union bound, budgets at its own level', '74.8', '0.0', '85.7', '0.0', '77.3', '0.0'],
            ['Per-leaf Clopper–Pearson admission', 'C23_pl_s', 'C23_pl_v', '0.0', '0.0', '0.0', '0.0'],
            ['Marginal LTT, one order (after [24])', 'C23_m1_s', 'C23_m1_v', '93.2', '99.5', '82.2', '82.1'],
            ['Marginal LTT, several orders (after [25])', 'C23_mm_s', 'C23_mm_v', '92.9', '99.9', '82.2', '75.1'],
            ['CERTA (multi-start LTT, Table 5)', '77.8', '2.2', '86.7', '1.5', '78.3', '0.1']], header_rows=2, center=True),
        d.footer('Plug-in with nominal budgets uses 1% for every class to select the exit set; like all rows, it is judged here against CERTA\'s '
                 'budgets (in Table 5 it was judged against the nominal budgets). Marginal procedures do not test the per-class risks.'),
        p('Table 12 makes the budget rule of Section 3.3 concrete. For a class with $n_{k}$ testing flows it lists the smallest budget that zero '
          'losses can certify at the per-start level $δ/5$, and, for factors $c$ = 1, 2, 3 and 4, the resulting budget and the number of losses '
          'that the fast path may incur on the class and still pass. Factor 1 sits on the zero-loss boundary, so one lossy flow of a small class '
          'blocks the test; factor 2 tolerates two losses; factors 3 and 4 tolerate five and eight to nine losses at looser budgets. The last rows '
          'give the empirical effect: with factor 1, CERTA certified 17% of CICIoMT2024 flows and none of CIC IIoT 2025, because a single lossy '
          'flow of a small class stopped every start; factor 2 certified 86.9% and 79.4%; factors 3 and 4 added about two percentage points of '
          'fast-path share but raised the re-split violation rate from 1.0% to 3.0–3.8% on CICIoMT2024 and from 0.0% to 0.8–1.8% on CIC IIoT '
          '2025, still within the 5% allowed.'),
        d.caption('**Table 12.** Budget rule $ε_{k}=\\max(ε_{rec}, c·ε_{min}(n_{k}))$ with $ε_{min}(n_{k})=1-(δ/5)^{1/n_{k}}$, $δ$ = 0.05, '
                  '$ε_{rec}$ = 1%, tested at level $δ/5$. Each cell gives $ε_{k}$ and, in parentheses, the largest number of observed losses that '
                  'still passes; 0* = exactly on the zero-loss boundary. Lower rows: test fast-path share (mean of five seeds) and re-split '
                  'violations (100 re-splits per seed).'),
        d.table([2150, 1250, 1500, 1500, 1500, 1567], [
            ['n_k', 'ε_min at δ/5', 'c = 1', 'c = 2 (used)', 'c = 3', 'c = 4'],
            ['50', '8.80%', '8.80% (0*)', '17.6% (2)', '26.4% (5)', '35.2% (9)'],
            ['100', '4.50%', '4.50% (0*)', '9.00% (2)', '13.5% (5)', '18.0% (9)'],
            ['200', '2.28%', '2.28% (0)', '4.55% (2)', '6.83% (5)', '9.11% (8)'],
            ['500', '0.92%', '1.00% (0)', '1.83% (2)', '2.75% (5)', '3.67% (8)'],
            ['1,000', '0.46%', '1.00% (2)', '1.00% (2)', '1.38% (5)', '1.84% (8)'],
            ['2,000', '0.23%', '1.00% (9)', '1.00% (9)', '1.00% (9)', '1.00% (9)'],
            ['n_k for ε_rec to apply', '', '459', '919', '1,380', '1,840'],
            ['CICIoT2023: share / viol.', '', 'C23_f1', 'C23_f2', 'C23_f3', 'C23_f4'],
            ['CICIoMT2024: share / viol.', '', '17.0% / 0.0%', '86.9% / 1.0%', '88.8% / 3.0%', '89.0% / 3.8%'],
            ['CIC IIoT 2025: share / viol.', '', '0.0% / 0.0%', '79.4% / 0.0%', '81.7% / 0.8%', '82.0% / 1.8%']], center=True)]

# 4.10 base rates and natural traffic
new += [h('4.10. Base Rates, Natural Traffic and the Gap to Published Accuracies'),
        p('Our benchmarks are attack-dominated (attacks are 55–96% of the test flows). Because a fixed classifier\'s behaviour on each class does '
          'not depend on how many flows of the other classes there are, the share of attack flows that the fast path clears is the same at any '
          'attack base rate, while the fast-path share and the meaning of the marginal miss budget change with it. The efficient fast path cleared '
          'C23_clear, 0.32% and 2.77% of the attack flows (CICIoT2023, CICIoMT2024, CIC IIoT 2025), almost all of them flows that the expert '
          'also called benign (the realised miss relative to the expert was C23_cm, 0.009% and 0.040% of the expert-flagged flows), and the '
          'deployed detector labelled C23_e2e, 0.62% and 3.1% of attack flows benign under both policies. Table 13 shows the fast-path share at '
          'lower attack shares and the implied bound of the marginal miss budget, which becomes vacuous at 0.1%. The conditional certificate '
          '$R_{miss|A}≤1%$ of Section 3.3 keeps the bound fixed at almost the same fast-path share as the marginal one on CICIoMT2024 and CIC IIoT 2025; '
          'on CICIoT2023, where benign flows are only 4.4% of the test split, it certified no benign exit and coincided with the secure policy. The secure policy\'s '
          'advantage in cost disappears on benign-dominated traffic: since it has no benign exits, its fast path answered only 0.1–1.1% of flows at '
          'attack shares of 0.1–1% on CICIoMT2024 and CIC IIoT 2025 (3.2–3.9% on CICIoT2023, where a few benign flows exit through attack leaves), '
          'so nearly every flow reaches the specialist. On CICIoT2023 the efficient policy also certified few benign exits, so it behaves almost like '
          'the secure one there.'),
        d.caption('**Table 13.** Fast-path share (%) at lower attack shares, obtained by reweighting the per-class exit rates of the test split '
                  '(CICIoT2023 / CICIoMT2024 / CIC IIoT 2025; five seeds). Implied bound = largest share of expert-flagged flows that the '
                  'marginal budget $ε_{miss}$ = 0.1% allows the fast path to clear.'),
        d.table([1500, 1500, 2160, 2160, 2147], [
            ['Attack share π_A', 'Implied bound ε_miss/π_A', 'Efficient policy', 'Secure policy', 'Conditional R_miss|A ≤ 1%'],
            ['as in benchmark', '0.10–0.18%', 'C23_sb / 86.9 / 79.4', 'C23_sbs / 84.6 / 34.2', 'C23_sbc / 86.5 / 79.7'],
            ['10%', '1%', 'C23_s10 / 71.4 / 93.4', 'C23_s10s / 8.9 / 6.3', 'C23_s10c / 72.4 / 93.8'],
            ['1%', '10%', 'C23_s1 / 69.8 / 96.3', 'C23_s1s / 1.1 / 0.6', 'C23_s1c / 70.9 / 96.7'],
            ['0.1%', '100% (vacuous)', 'C23_s01 / 69.7 / 96.5', 'C23_s01s / 0.3 / 0.1', 'C23_s01c / 70.7 / 97.0']], center=True, left_cols=()),
        d.footer('The share of attack flows cleared by the fast path does not depend on the attack share (see text). The secure policy has no benign '
                 'exits ($R_{miss}$ ≡ 0).'),
        p('De-duplication changes what is measured: in the raw captures, frequent flow types dominate, whereas our test splits count each unique '
          'vector once. Weighting the test vectors by their raw multiplicity (natural traffic), CERTA\'s macro-F1 was 0.731, 0.818 and 0.788 (expert '
          '0.726, 0.818 and 0.784; XGBoost 0.732, 0.817 and 0.779; CatBoost 0.730, 0.818 and 0.778), so the comparison does not change. The fast path '
          'answered 86.1%, 91.9% and 79.5% of natural traffic, more than of the de-duplicated test split (77.8%, 86.9% and 79.4%), because frequent '
          'flow types exit more often; the certificate itself refers to the de-duplicated distribution.'),
        p('Table 14 shows where the gap to the 95–99% accuracies commonly published for these datasets comes from. We trained the expert '
          'configuration on 600,000 raw rows per dataset (all 227,191 windows of CIC IIoT 2025), without per-class caps, under progressively '
          'stricter protocols. On CICIoT2023, the IAT capture-time feature alone accounts for the published level: with it, accuracy was 99.1%; '
          'without it, 88.8%, and macro-F1 fell from 0.711 to 0.621. On CICIoMT2024 and CIC IIoT 2025, IAT plays no role, but 37% and 35% of '
          'the raw rows belong to feature vectors that carry conflicting labels; removing them raised macro-F1 from 0.705 to 0.754–0.760 and from '
          '0.727 to 0.778. Accuracy stays high under every protocol because it is dominated by large flood classes, whereas macro-F1 weights the '
          'fine-grained minority classes (DoS versus DDoS variants, web attacks, reconnaissance) that remain hard once the shortcuts are '
          'removed.'),
        d.caption('**Table 14.** Accuracy / macro-F1 of the expert configuration on raw rows under progressively stricter protocols (70/30 split; '
                  '600,000 raw rows per dataset, all 227,191 for CIC IIoT 2025; no per-class caps, hence lower macro-F1 than Table 3).'),
        d.table([3467, 2000, 2000, 2000], [
            ['Protocol', 'CICIoT2023', 'CICIoMT2024', 'CIC IIoT 2025'],
            ['P1 raw rows, random row split, all features', '0.991 / 0.711', '0.856 / 0.706', '0.857 / 0.727'],
            ['P2 as P1 without IAT', '0.888 / 0.621', '0.854 / 0.705', '0.857 / 0.727'],
            ['P3 raw rows, vector-disjoint, conflicts removed', '0.891 / 0.625', '0.922 / 0.760', '0.849 / 0.778'],
            ['P4 unique vectors, vector-disjoint (this paper)', '0.886 / 0.627', '0.870 / 0.754', '0.847 / 0.778'],
            ['Duplicate rows / rows in conflicting vectors', '8.1% / 0.7%', '60.6% / 36.7%', '35.1% / 34.8%']], center=True)]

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
        p('Table 8 has no point of comparison, so Table 16 repeats the attack against a standalone decision tree (the baseline of Table 3), '
          'default one-vs-all XGBoost and the reference expert, with the same 2,000 attack flows per seed and the same per-feature bound $τ$ (in '
          'standard deviations). For the trees, the attack is the exact projection onto the nearest benign leaf, as in Table 8. The ensembles have '
          'no leaf structure to project onto, so we use two attacks: the projections that fool CERTA\'s screener, transferred to the ensemble, '
          'and a score-guided random search with up to 1,000 queries per flow. The two attack families differ in strength, so rows are comparable '
          'within an attack, not across attacks. Perturbations were then restricted to what an attacker can change in real traffic: only timing, '
          'size, rate, TTL and window features may move; sizes and durations may only grow (padding, delay); protocol and flag indicators are '
          'fixed because the attack needs them; and derived statistics such as variance, covariance and magnitude are left unchanged [63,64,82,83]. '
          'This approximates problem-space evasion but does not reproduce it, because unchanged derived statistics can leave a window internally '
          'inconsistent.'),
        p('The cascade does not make the detector easier to evade than the models it is built from. Every model was evadable in unconstrained '
          'feature space: the standalone tree in 77–100% of flows at $τ$ = 0.5, and XGBoost and the expert in 94–100% under the query attack (the '
          'expert on CICIoT2023 in 25% at $τ$ = 0.5 and 96% at $τ$ = 2), against 17–100% for CERTA\'s efficient policy and 8–30% for its secure '
          'policy under the projection attack. Realisability constraints reduced evasion substantially but did not remove it: at $τ$ = 2, the '
          'standalone tree was still evaded in 42–75% of flows, XGBoost and the expert in 38–79% under the query attack on CICIoMT2024 and CIC IIoT '
          '2025 but only 6–9% on CICIoT2023, CERTA\'s efficient policy in 4–28% and its secure policy in 4–9%. We did not run the query attack against CERTA itself; '
          'because its slow path is a boosted model like the expert, we expect it to be similarly susceptible, so the secure policy\'s low '
          'numbers reflect the projection attack and should not be read as robustness.'),
        d.caption('**Table 16.** Share of attack flows (%) labelled benign under white-box evasion at $τ$ = 0.5 / 2 (five seeds), in unconstrained '
                  'feature space and under realisable perturbations. Proj. = exact projection onto the nearest benign leaf; transfer = projections '
                  'that fool CERTA\'s screener; query = score-guided search.'),
        d.table([2667, 1100, 1100, 1100, 1100, 1100, 1100], [
            ['Model (attack)', ('CICIoT2023', 2), ('CICIoMT2024', 2), ('CIC IIoT 2025', 2)],
            ['', 'Free', 'Realis.', 'Free', 'Realis.', 'Free', 'Realis.'],
            ['Decision tree (proj.)', 'C23_dt_f', 'C23_dt_r', '77 / 98', '68 / 75', '100 / 100', '30 / 42'],
            ['XGBoost (transfer)', 'C23_xt_f', 'C23_xt_r', '13 / 13', '6 / 7', '59 / 61', '3 / 4'],
            ['XGBoost (query)', 'C23_xq_f', 'C23_xq_r', '96 / 100', '64 / 76', '100 / 100', '39 / 67'],
            ['Reference expert (transfer)', 'C23_et_f', 'C23_et_r', '11 / 11', '4 / 7', '28 / 28', '3 / 4'],
            ['Reference expert (query)', 'C23_eq_f', 'C23_eq_r', '94 / 100', '67 / 79', '99 / 100', '26 / 38'],
            ['CERTA, efficient (proj.)', '17 / 25', 'C23_ce_r', '47 / 95', '17 / 28', '100 / 100', '9 / 17'],
            ['CERTA, secure (proj.)', 'C23_cs_f', 'C23_cs_r', '10 / 11', '5 / 9', '30 / 31', '3 / 4']], header_rows=2, center=True),
        d.footer('CERTA, efficient, unconstrained: Table 8 (exact nearest benign exit leaf). Realisable values for the efficient policy come from '
                 'the follow-up run with the same exact search.')]

# 4.13 non-CIC
new += [h('4.13. Generalisation Beyond the CIC Ecosystem'),
        p('All three main datasets come from the Canadian Institute for Cybersecurity and share its testbed conventions and feature extractors. We '
          'therefore ran the complete pipeline, unchanged, on the network train–test subset of ToN-IoT [80], collected by a different group on a '
          'different testbed with Zeek-based flow features (the 211,043-flow version distributed through Hugging Face). Addresses, ports, '
          'timestamps and free-text fields were removed, the remaining categorical fields were encoded as codes, duplicates were merged (55.7% '
          'of the rows were duplicates) and 169 conflicting vectors were removed, leaving 93,275 unique vectors in ten classes. Splits, budgets, '
          'expert and specialist settings were those of CICIoMT2024, fixed before the run, with five seeds; GPU stages and single-thread timing '
          'ran in one GPU session (Intel Xeon 2.0 GHz virtual CPU).'),
        p('The results reproduce the pattern of the main study (Table 17). CERTA reached macro-F1 0.950, within 0.003 of the best baseline '
          '(CatBoost, 0.952) and above its own expert (0.949), at 0.93 µs per flow, 5.7× less than its expert and 8.6× less than CatBoost; only '
          'the standalone decision tree was cheaper, at 0.938 macro-F1. The fast path answered 93.8% of flows, and 0.8% of the 1,000 re-splits '
          'violated a budget. Six of the ten classes were certified at the 1% recall budget; the two smallest received 6.1% (mitm) and 22.3% '
          '(ransomware). ToN-IoT is easier than the CIC datasets under the same protocol, so it shows that the procedure transfers, not that the '
          'difficulties of the CIC datasets are specific to them.'),
        d.caption('**Table 17.** ToN-IoT (network) under the leakage-aware protocol (mean ± s.d. over five seeds; cost = median single-thread µs per '
                  'flow at batch 1024).'),
        d.table([2667, 1700, 1700, 1700, 1700], [
            ['Method', 'Macro-F1', 'µs/flow', 'Fast-path share', 'Violations'],
            ['CERTA', '0.950 ± 0.003', '0.93', '93.8 ± 1.3%', '0.8%'],
            ['Reference expert (vector-leaf XGBoost)', '0.949 ± 0.002', '5.26', '—', '—'],
            ['CatBoost', '0.952 ± 0.004', '7.96', '—', '—'],
            ['XGBoost (one-vs-all)', '0.951 ± 0.004', '29.8', '—', '—'],
            ['Two-stage DT→ensemble [10]', '0.948 ± 0.003', '74.5', '—', '—'],
            ['Random forest', '0.947 ± 0.003', '18.4', '—', '—'],
            ['LightGBM', '0.941 ± 0.008', '16.4', '—', '—'],
            ['Decision tree', '0.938 ± 0.004', '0.29', '—', '—'],
            ['MLP', '0.932 ± 0.004', '2.89', '—', '—'],
            ['Early-exit DNN [11]', '0.917 ± 0.007', '2.16', '—', '—']], center=True, left_cols=(0,))]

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
    '(Table 10) it is a factor of 2–4 at matched accuracy, and on CIC IIoT 2025 a tuned random forest was 0.006 more accurate at 12 times the cost. At batch 1, per-call overheads dominate and CERTA is about 3× faster than its expert and close to a '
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
    '95–99% accuracies commonly published for these datasets. Table 14 traces most of that gap to the protocol: on CICIoT2023 the IAT '
    'shortcut alone lifts accuracy from 89% to 99%, and on the other two datasets about a third of the raw rows sit in label-conflicting '
    'vectors; the rest reflects the difficulty of fine-grained classes (for example DoS versus DDoS variants) once those are removed. The '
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
    'complementary. Re-certification needs recent calibration data from the deployment: the per-class recall risks also need recent labels, '
    'whereas the label-free variant certifies only the miss and disagreement risks, and on CIC IIoT 2025 it exceeded its budget in the last third '
    'of the chronological data for two of five seeds (Appendix Table A5). (ii) The guarantee is relative to the reference expert. It bounds what the shortcut adds to the expert\'s errors, not the '
    'expert\'s own errors, and the capture split of CICIoMT2024 shows that the expert itself can fail to generalise. (iii) The specialist slow path '
    'is evaluated empirically and is not covered by the certificate; with the reference expert as the slow path, the per-class recall statement '
    'applies to the whole detector, at the cost shown in Table 3\'s reference row. (iv) Per-class budgets are only as tight as the class counts in '
    'the calibration data allow, and on CIC IIoT 2025 they are loose for every attack class. (v) The miss budget is a share of all traffic, so on '
    'benign-dominated traffic it must be scaled to the attack share or replaced by its conditional version (Section 4.10). (vi) The certificate '
    'gives no protection against adaptive attackers; the efficient policy is easily evaded in feature space, and our evasion analysis is in feature '
    'space with realisability constraints, not in the problem space of actual packets. (vii) Costs exclude flow reconstruction and feature '
    'extraction, and were measured on x86 cloud virtual CPUs, not on ARM gateway hardware or a deployed gateway under load. (viii) Absolute detection '
    'quality on CICIoT2023 is not deployable for any method (about 22% benign false positives). (ix) The three main datasets share one ecosystem; '
    'ToN-IoT (Section 4.13) is a first step beyond it.')

d.replace('CERTA makes the shortcut in a cascaded IoT intrusion detector auditable.',
    'CERTA makes the shortcut in a cascaded IoT intrusion detector auditable. A decision tree distilled from a gradient-boosted expert answers '
    'most flows, and Learn-then-Test certifies which tree leaves may do so: with probability at least 95%, the shortcut disagrees with the expert, '
    'clears attack traffic the expert would flag, and costs each class expert-correct recall only within stated budgets. The guarantee is relative '
    'to the expert, not to ground truth, and the specialist that handles deferred flows is not covered by it; with the expert as slow path, the '
    'per-class statement holds for the whole detector. Per-class budgets are only as tight as the calibration counts allow, and were loose for '
    'every attack class of CIC IIoT 2025. On three leakage-aware IoT benchmarks and one dataset outside the CIC ecosystem, CERTA matched the '
    'most accurate baselines in macro-F1, answered 78–87% of flows on the fast path at a few microseconds per flow, and its budgets held in '
    'thousands of re-splits where an uncertified rule failed in a quarter to half of them. Two limits matter most in practice: the efficient '
    'policy is easily evaded by an adaptive attacker, against which the certificate offers no protection, and no method, CERTA included, '
    'generalised to new capture sessions, where re-certification can preserve agreement with the expert but not the expert\'s accuracy. Future '
    'work will study certified slow paths, certified re-calibration under continuous drift with confidence sequences, and problem-space evasion.')
d.insert_after('CERTA makes the shortcut in a cascaded IoT intrusion detector auditable.', [d.para(T, 'By lowering the per-flow cost of inspection on shared gateway CPUs while keeping the protection of every attack class auditable, CERTA supports resilient infrastructure (SDG 9), safer smart cities and connected healthcare (SDG 11) and energy efficiency at the network edge (SDG 7) [90].')])

# ============================================================ back matter
d.replace('Data Availability Statement:',
    '**Data Availability Statement:** The datasets analysed in this study are publicly available: CICIoT2023, CICIoMT2024 and CIC IIoT 2025 '
    '(DataSense) from the Canadian Institute for Cybersecurity, University of New Brunswick, ToN-IoT from the University of New South Wales, and '
    'their public Kaggle mirrors. The code, split identifiers, trained models and the design log are available at https://github.com/b-kiani/kaggle-runner (branch revision-r1; results in branch results).')
d.replace('Acknowledgments:',
    '**Acknowledgments:** During the preparation of this study, the authors used Claude (Anthropic, San Francisco, CA, USA) for literature '
    'search, experimental design and code, analysis and drafting of the text, as described in Section 3.10. The authors have reviewed and edited '
    'the output and take full responsibility for the content of this publication.')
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
    d.caption('**Table A3.** Per-dataset effect sizes: macro-F1 difference CERTA − baseline on the test split (mean over five seeds), and the '
              'number of seeds whose 95% paired bootstrap interval (1,000 resamples of test flows) excludes zero.'),
    d.table([2467, 2333, 2333, 2334], [
        ['Baseline', 'CICIoT2023', 'CICIoMT2024', 'CIC IIoT 2025'],
        ['TabM', 'C23_bt_tabm', '+0.0117 (5/5)', '+0.0064 (2/5)'],
        ['XGBoost', 'C23_bt_xgb', '+0.0008 (0/5)', '+0.0084 (3/5)'],
        ['CatBoost', 'C23_bt_cat', '+0.0001 (0/5)', '+0.0094 (5/5)'],
        ['Random forest', 'C23_bt_rf', '+0.0295 (5/5)', '+0.0063 (3/5)']], center=True),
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
        ['Certificate (part evaluated)', 'Fast path %', 'Miss (‰)', 'Disagreement (%)', 'Seeds over budget'],
        ['With labels (part 1, calibration)', '79.4', '0.20', '0.24', '0 / 5'],
        ['With labels (part 2)', '77.9', '0.06', '0.27', '0 / 5'],
        ['With labels (part 3)', '77.0', '0.12', '0.35', '0 / 5'],
        ['Label-free (part 1, calibration)', '82.8', '0.29', '0.66', '0 / 5'],
        ['Label-free (part 2)', '81.2', '0.13', '0.78', '0 / 5'],
        ['Label-free (part 3)', '80.7', '0.16', '0.89', '2 / 5']], center=True),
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
 'Kiani Kalejahi, B.; Shormakova, A.; Rakhimova, D.; Aliyevna, U.K.; Sambetbayeva, A.; Sarsenbayeva, A.; Rajabi, M.J. Expiring Robust Order-Statistic Support for Adaptive MQTT Rate Thresholds Under Delayed and Unreliable Reviews. Computers 2026, 15, 942. https://doi.org/10.3390/computers15120942',
 'Okey, O.D.; Maidin, S.S.; Adasme, P.; Lopes Rosa, R.; Saadi, M.; Carrillo Melgarejo, D.; Zegarra Rodríguez, D. BoostedEnML: Efficient Technique for Detecting Cyberattacks in IoT Systems Using Boosted Ensemble Machine Learning. Sensors 2022, 22, 7409. https://doi.org/10.3390/s22197409',
 'Fahim-Ul-Islam, M.; Chakrabarty, A.; Alam, M.G.R.; Maidin, S.S. A Resource-Efficient Federated Learning Framework for Intrusion Detection in IoMT Networks. IEEE Trans. Consum. Electron. 2025, 71, 4508–4521. https://doi.org/10.1109/TCE.2025.3544885',
 'Phani Praveen, S.P.; Sharma, K.; Parashar, D.; Murthy, V.S.N.; Sirisha, U.; Dewi, D.A. Design of an iterative method for adaptive federated intrusion detection for energy-constrained edge-centric 6G IoT cyber-physical systems. Sci. Rep. 2025, 15, 41387. https://doi.org/10.1038/s41598-025-25293-w',
 'Hajlaoui, R.; Shalaby, M.; Alfilh, R.H.C.; Sawaran Singh, N.S.S. Combination of quantum-based optimizer and feature pyramid network for intrusion detection in Cloud-IoT environments. Sci. Rep. 2026, 16, 7244. https://doi.org/10.1038/s41598-026-35242-w',
 'Lai, N.; Dewi, D.A.; Maidin, S.S.; Xiao, W.; Zhao, S.; Hu, Q. A comprehensive review of lightweight deep learning models for edge computing with future directions. Discov. Comput. 2026, 29, 110. https://doi.org/10.1007/s10791-026-10021-3',
 'United Nations General Assembly. Transforming Our World: The 2030 Agenda for Sustainable Development; Resolution A/RES/70/1; United Nations: New York, NY, USA, 2015. Available online: https://sdgs.un.org/2030agenda (accessed on 19 December 2026).',
]
# numbers 67..84 in order above; 82=Pierazzi,83=Apruzzese,84=Treelite
last_ref = d.find('Apruzzese, G.; Laskov, P.')
d.items[last_ref + 1:last_ref + 1] = [d.para('MDPI81references', r) for r in NEWREFS]

open(OUT, 'w', encoding='utf-8').write(d.xml())
print('ok', len(d.items))
