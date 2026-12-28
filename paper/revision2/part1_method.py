import re
# ============================================================ Section 3
# -- equation (4): closing bracket; new equation (5) for the conditional miss risk
i = 46
eq = d.items[i]
rows = re.findall(r'<w:tr[ >].*?</w:tr>', eq, flags=re.S)
r4 = rows[2]
MR = lambda t, up=True: ('<m:r>' + ('<m:rPr><m:sty m:val="p"/></m:rPr>' if up else '') +  # noqa: E731
                         f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>{"<w:highlight w:val=%syellow%s/>" % (chr(34), chr(34)) if d.mark else ""}</w:rPr><m:t>{t}</m:t></m:r>')
m = re.search(r'(<m:dPr><m:begChr m:val="\["/>)<m:endChr m:val="\|"/>(.*?</m:dPr><m:e>.*)</m:e></m:d>(.*?)(<m:r><m:rPr><m:sty m:val="p"/></m:rPr><w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t>,</m:t></m:r></m:oMath>)', r4, flags=re.S)
assert m and 'Y' in m.group(3)
r4n = r4[:m.start()] + m.group(1) + '<m:endChr m:val="]"/>' + m.group(2) + MR('|') + m.group(3) + '</m:e></m:d>' + m.group(4) + r4[m.end():]
r5 = rows[0].replace('(2)', '(5)')
eq5 = ('<m:oMathPara>' + d.math('R_{miss|A}(S)=\\Pr[l(X)∈S, c(l(X))=0 | f_{R}(X)≠0].', 'yellow' if d.mark else None) + '</m:oMathPara>')
r5 = re.sub(r'<m:oMathPara>.*?</m:oMathPara>', lambda _: eq5, r5, flags=re.S)
r5 = r5.replace('<w:r><w:t>(5)</w:t></w:r>', d.runs('(5)'))
d.items[i] = eq.replace(r4, r4n + re.sub(r' w14:(paraId|textId)="\w+"', '', r5))
d.items[52] = d.items[52].replace('<w:t>(5)</w:t>', '<w:t>(6)</w:t>')
assert '(6)' in d.text(d.items[52])

d.edit(47, (' is the share of traffic that the fast path clears as benign although the expert flags it as an attack; ',
            ' is the share of **all** traffic that the fast path clears as benign although the expert flags it as an attack, and $R_{miss|A}$ in Equation (5) is the same event as a share of the **flagged** traffic only; '),
       ('If all three are within budgets ', 'If all four are within budgets $ε_{miss|A}$, '),
       (' of the traffic as benign where ', ' of all traffic and at most $ε_{miss|A}$ of the flagged traffic as benign where '),
       (" need only the expert's outputs, not labels.", " need only the expert's outputs, not labels, and so does $R_{miss|A}$."))

d.retail(48, 'An operator with benign-dominated traffic should set ',
         'We therefore certify the conditional risk $R_{miss|A}$ together with the marginal one. It is also label-free and is tested in the same way, with $n_{r}$ '
         'equal to the number of expert-flagged calibration flows. Its budget, $ε_{miss|A}$ = 0.2%, is the bound that the marginal budget implies in our pools '
         '(at most 0.1%/0.53 = 0.19%), rounded up; it was derived from the flagged shares, not from the losses. Testing this fourth risk left the exit sets of all 15 '
         'dataset–seed runs of the main study, and of the five ToN-IoT runs, unchanged, leaf for leaf, so every result below carries both certificates. The conditional risk does not scale with the attack share, but it '
         'refers to the mix of flagged traffic in the calibration data; Section 4.10 shows what this means where attacks are rare.')
d.retail(49, 'The budgets used throughout are ', 'The budgets used throughout are $δ=0.05$, $ε_{miss}=0.001$, $ε_{miss|A}=0.002$, $ε_{cons}=0.01$ and $ε_{rec}=0.01$.')

# Algorithm 1
alg = d.items[56]
row = [r for r in re.findall(r'<w:tr[ >].*?</w:tr>', alg, flags=re.S) if 'Input:' in d.text(r)][0]
par = re.search(r'<w:p[ >].*?</w:p>', row, flags=re.S).group(0)
d.items[56] = alg.replace(par, d._edit_par(par, '; starts ', ', $ε_{miss|A}$; starts '))

# Proposition 1, proof and scope
d.edit(58, (' over split B, the exit set returned by Algorithm 1 satisfies ', ' over split B, the exit set returned by Algorithm 1 satisfies $R_{miss|A}(S)≤ε_{miss|A}$, '))
d.edit(59, (' flows of the testing split are i.i.d. draws from the class-conditional distribution. The budget ',
            ' flows of the testing split are i.i.d. draws from the class-conditional distribution (likewise the expert-flagged flows, conditionally on their number). The budget '))
d.edit(61, (' flags, and its loss of expert-correct recall on every class,', ' flags, as a share of all traffic and of the flagged traffic, and its loss of expert-correct recall on every class,'))
d.edit(62, ('costs about 3.5–6.4 µs per flow', 'costs about 3.5–6.5 µs per flow'))
d.insert_after(64, [d.para(T, 'The i.i.d. assumption of Proposition 1 holds only approximately in our benchmarks. Calibration and test flows are drawn at random from one pool, but '
    'consecutive windows of a scenario and flows of one capture session are correlated, and the pool itself comes from a limited number of sessions. The certificate therefore '
    'speaks about further flows from the same sessions, not about new ones. Section 4.10 measures how much this matters by re-splitting whole blocks and whole scenarios.')])
S = 1        # blocks inserted so far (indices below refer to the reviewed manuscript)

# Section 3.6
d.edit(69 + S, (" depend only on ", ", like $R_{miss|A}$, depend only on "))

# Section 3.7
d.edit(73 + S, ('Section 4.10 also reports results weighted by how often each vector occurs in the raw capture.',
                'Section 4.10 also reports results weighted by how often each vector occurs in the raw capture, and a run that keeps the conflicting vectors.'),
       ('consecutive windows of a scenario are correlated, and ', 'consecutive windows of a scenario are correlated, so the i.i.d. assumption of Proposition 1 holds only approximately (Section 4.10), and '))

# Section 3.9
d.edit(82 + S, ('Efficiency is the median single-thread CPU time per flow at batch size 1024 (primary),',
                'Efficiency is the single-thread CPU time per flow at batch size 1024 (primary; median over the timing repetitions of a seed),'),
       ('with one thread (Intel Xeon 2.2 GHz or AMD EPYC 7B12 virtual CPUs on Kaggle);',
        'with one thread (Intel Xeon 2.2 GHz virtual CPUs on Kaggle for 14 of the 15 dataset–seed runs, AMD EPYC 7B12 for CIC IIoT 2025 seed 4);'),
       ('Costs exclude flow reconstruction and feature extraction,',
        'Absolute costs vary between shared cloud machines and sessions, so our primary cost measure is the ratio of a method\'s cost to that of CERTA **within the same session**, '
        'reported as the median and range over the five seeds (Appendix Table A6); absolute costs are means over the five seeds and are given with their minimum and maximum. '
        'Costs exclude flow reconstruction and feature extraction,'))

# Section 3.10 and data availability
d.edit(84 + S, ('branch revision-r1;', 'branch revision-r2;'),
       ('In one case a baseline was re-run after a fix:', 'Exceptions are the analyses added in the second revision (the conditional miss budget, cross-fitting, block-wise re-splits, the runs with conflicting vectors and the common query attack), which were decided after the main results were known and are marked as such in the log. '
        'In one case a baseline was re-run after a fix:'))
d.edit('Data Availability Statement', ('branch revision-r1;', 'branch revision-r2;'))
d.edit(85 + S, ('The authors reviewed, verified and edited all outputs and take full responsibility', 'The authors reviewed and edited the output and take full responsibility'))
d.append(85 + S, 'For this revision, the exit sets of all 15 main runs were recomputed from the stored leaf assignments and agreed with the reported ones leaf for leaf, and the numbers that are new or '
                 'changed in this revision were generated by scripts from the released result files. '
                 'The macro-F1 values of seven of the 13 rows of Table 3 (CERTA under both policies, the reference expert, the decision tree, random forest, LightGBM and the two-stage detector; 105 dataset–seed values) were also recomputed from the stored test '
                 'predictions with separately written code and agreed with the reported ones to rounding error; the predictions of the other six methods were not stored. These checks are automated and do not replace verification by a person.')
i = d.find('Figure 1.')
d.append(i, 'The certificate bounds the miss risk as a share of all traffic and as a share of the traffic that the expert flags.')
