# ============================================================ title, abstract, contributions, discussion, conclusions
d.edit('CERTA: Certified Fast Paths', ('Recall Guarantees', 'Recall Budgets'))
exec(open(os.path.join(HERE, "part4b_evasion_claims.py"), encoding="utf-8").read())     # defines EV_ABS, EV_LIM, EV_CON

d.replace('IoT gateways must inspect every flow',
    'IoT gateways must inspect every flow within a tight CPU budget, but cascaded and early-exit detectors choose their shortcuts heuristically, so an operator cannot bound what the shortcut costs in detection. We propose CERTA, whose '
    'fast path is a decision tree distilled from a gradient-boosted reference expert; Learn-then-Test with exact binomial tests certifies which tree leaves may answer alone. The guarantee is relative to the expert, not to ground truth: '
    'with probability at least 95%, the fast path disagrees with the expert on at most 1% of traffic, clears as benign at most 0.1% of all traffic and 0.2% of the flows that the expert flags, and loses at most a budgeted share of each '
    'class\'s expert-correct recall. Only classes with enough calibration flows reach the requested recall budget of 1%: on de-duplicated, vector-disjoint versions of CICIoT2023, CICIoMT2024 and CIC IIoT 2025, 7 of 34, 3 of 19 and 35 of 36 '
    'classes missed it, and on the last the budget exceeded 10% for 11 classes. CERTA answered 78–87% of flows on the fast path and matched the most accurate of ten default baselines in macro-F1 (at most 0.003 below it, and highest on two datasets), but a '
    'tuned random forest was 0.006 ahead on one. It cost 2.7–6.4 µs per flow on one CPU thread, 2.8–5.3 times less than its expert and 2–4 times less than cost-matched tuned boosting. A secure policy without benign exits cost '
    '6.4, 3.1 and 7.2 µs (1.0, 1.15 and 2.2 times as much) at the same macro-F1. Budgets were violated in at most 2.2% of random re-splits per dataset (nominal 5%), but in 11.5% when whole scenarios of CIC IIoT 2025 were held out. '
    + EV_ABS + ' No method, CERTA included, generalised to new capture sessions.')

i = d.find('A certified fast path for IoT intrusion detection.')
d.edit(i, (', three risks defined relative to the expert hold at once: disagreement with the expert, traffic cleared as benign that the expert flags, and the expert-correct recall lost on every class, benign included.',
           ', the following risks, all defined relative to the expert, stay within budget at once: disagreement with the expert; clearing as benign what the expert flags, at most 0.1% of all traffic and 0.2% of the flagged flows (Table 13 shows '
           'what this means at other attack shares); and the expert-correct recall lost on every class, benign included.'),
       ('for small classes they are only as tight as the calibration counts allow (Section 3.3).',
        'for small classes they are only as tight as the calibration counts allow: the requested 1% could not be certified for 7 of 34, 3 of 19 and 35 of 36 classes of the three datasets (Section 4.7).'))
i = d.find('A certification procedure that reaches the budgets in practice.')
d.edit(i, ('Together they raise the certified share of flows by up to 11 percentage points over plain fixed-sequence testing, without weakening the guarantee.',
           'Their gain depends on the calibration data. Over plain fixed-sequence testing it is 11 percentage points of certified traffic on CIC IIoT 2025 (68.1% against 79.4%), where calibration data are scarce, 1.6 points on CICIoMT2024 and none on '
           'CICIoT2023 (Table 6); over a union bound it is one to three points (Table 11). Cross-fitting the calibration data tightens the budgets of small classes further (Section 4.9).'))
i = d.find('A specialist slow path and two operating modes.')
d.edit(i, ('A secure policy whose fast path never clears traffic as benign removes the benign shortcut as an evasion surface.',
           'A secure policy, whose fast path never clears traffic as benign, removes the benign shortcut at 1.0–2.2 times the cost of the efficient policy; it does not make the detector robust to evasion (Section 4.12).'),
       ('Because the miss and disagreement risks need no labels,', 'Because the miss risks and the disagreement risk need no labels,'))
i = d.find('A leakage-aware, efficiency-aware benchmark.')
d.edit(i, ('all timed on one CPU thread on the same machine;', 'all timed on one CPU thread and compared within the same session;'),
       ('new capture sessions and adaptive attackers.', 'new capture sessions, correlated and label-conflicting traffic, and adaptive attackers, who are given the same attack on CERTA and on the expert that it replaces.'))

# ------------------------------------------------------------ discussion
i = d.find('Efficiency in context.')
d.edit(i, ('on CICIoT2023 the early-exit DNN and the MLP were cheaper.', 'on CICIoT2023 the early-exit DNN was cheaper and the MLP equally cheap.'),
       ('a factor of 2.8–5.3 from the certified cascade;', 'a factor of 2.8–5.3 from the certified cascade;'))
i = d.find('Limitations.')
d.edit(i, ('it is not natural traffic and not new sessions or networks.', 'it is not natural traffic and not new sessions or networks. Independence holds only approximately, because consecutive windows and flows of one session are correlated: '
           f'when whole scenarios were held out, {100 * BL["v_any"]:.1f}% of the re-splits violated a budget (Section 4.10).' + CONFLICT_LIM),
       ("at the cost shown in Table 3's reference row", 'at a cost of 3.5–6.5 µs per flow (Section 4.1)'),
       ('and on CIC IIoT 2025 they are loose for every attack class.', 'and on CIC IIoT 2025 all 35 attack classes missed the requested 1%.'),
       ('(v) The miss budget is a share of all traffic, so on benign-dominated traffic it must be scaled to the attack share or replaced by its conditional version (Section 4.10).',
        '(v) The marginal miss budget is a share of all traffic and says little where attacks are rare. The conditional budget removes this dependence but still refers to the mix of flagged traffic in the calibration data, so it must be re-certified '
        'on traffic with the operator\'s own mix (Section 4.10).'),
       ('(vi) The certificate gives no protection against adaptive attackers; the efficient policy is easily evaded in feature space, and our evasion analysis is in feature space with realisability constraints, not in the problem space of actual packets.',
        '(vi) ' + EV_LIM + ' Our evasion analysis is in feature space with realisability constraints, not in the problem space of actual packets.'))

# ------------------------------------------------------------ conclusions
i = d.find('CERTA makes the shortcut in a cascaded IoT intrusion detector auditable.')
d.edit(i, ('Per-class budgets are only as tight as the calibration counts allow, and were loose for every attack class of CIC IIoT 2025.',
           'Per-class budgets are only as tight as the calibration counts allow: 35 of 36 classes of CIC IIoT 2025 missed the requested 1%, and cross-fitting the calibration data narrows this gap but does not close it.'),
       ('Two limits matter most in practice: the efficient policy is easily evaded by an adaptive attacker, against which the certificate offers no protection, and no method,', 'Two limits matter most in practice: ' + EV_CON + ' No method,'),
       ('certified slow paths, ', 'certified slow paths, cross-fitted certificates, '))
