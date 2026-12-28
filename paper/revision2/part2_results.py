# ============================================================ Section 4.1, Table 3
C3 = 89 + S
old = d.cells(C3)
M3 = ["XGBoost", "LightGBM", "CatBoost", "RandomForest", "DecisionTree", "MLP", "TabM", "RealMLP", "EarlyExit-DNN", "TwoStage-DT-Ens", "Ours", "XGBvec"]
raw = re.findall(r'<w:tr[ >].*?</w:tr>', d.items[C3], flags=re.S)
und = [['w:u w:val' in c for c in re.findall(r'<w:tc>.*?</w:tc>', r, flags=re.S)] for r in raw]
bld = [['<w:b/>' in c for c in re.findall(r'<w:tc>.*?</w:tc>', r, flags=re.S)] for r in raw]


def rng(ds, m):
    c = TB["cost"][ds][m]
    return f"\n~<<({sig(c['min'])}–{sig(c['max'])})>>"


def msd(ds, m, col="macro_f1"):
    v = ROWS[(ROWS.dataset == ds) & (ROWS.method == m)][col]
    assert len(v) == 5
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"


rows = [["Method", ("CICIoT2023", 2), ("CICIoMT2024", 2), ("CIC IIoT 2025", 2), ("Avg. rank", 2)],
        ["", "Macro-F1 ↑", "µs/flow ↓", "Macro-F1 ↑", "µs/flow ↓", "Macro-F1 ↑", "µs/flow ↓", "F1 ↓", "Cost ↓"]]
for k, m in enumerate(M3):
    r = [x.replace("*", "") for x in old[k + 2]]
    for j, ds in enumerate(DS):                                   # the printed means must equal the released data
        c = TB["cost"][ds][m]
        assert abs(float(r[2 + 2 * j].replace(",", "")) - c["mean"]) <= 0.006 * c["mean"] + 0.006, (m, ds, r[2 + 2 * j], c["mean"])
    cells_ = []
    for j, x in enumerate(r):
        y = ("_u_" if und[k + 2][j] else "") + (f"**{x}**" if bld[k + 2][j] and j else x)
        if j in (2, 4, 6):
            y += rng(DS[(j - 2) // 2], m)
        cells_.append(y)
    if m == "XGBvec":
        cells_[0] = "*Reference expert* $f_{R}$ *alone*"
        rows.append(["<<CERTA, secure policy>>"] + sum([[f"<<{msd(ds, 'Ours-secure')}>>", f"<<{sig(TB['cost'][ds]['Ours-secure']['mean'])}>>" + rng(ds, "Ours-secure")] for ds in DS], []) + ["<<—>>", "<<—>>"])
    if m == "Ours":
        cells_[0] = "**CERTA (ours)**"
    rows.append(cells_)
d.items[C3] = d.table2([2050, 1120, 1130, 1120, 1130, 1120, 1130, 560, 560], rows, header_rows=2, borders_after=(11, 13))

d.edit(88 + S, ('(µs per flow, batch 1024, median over seeds)', '(µs per flow, batch 1024; mean over the five seeds, minimum–maximum in parentheses below each mean)'))
d.edit(90 + S, (' is a component of CERTA and is not ranked.', ' is a component of CERTA and is not ranked, and neither is the secure policy, a variant of CERTA (Section 3.6).'),
       ('Costs are medians of the per-seed medians;', 'Each seed contributes the median over its timing repetitions. Cost ratios within a session, the primary cost comparison, are in Appendix Table A6;'))

d.edit(91 + S, ("On every dataset, CERTA's mean macro-F1 was within 0.003 of the best method: it was highest on CICIoMT2024",
                "On every dataset, CERTA's mean macro-F1 was at most 0.003 below that of the best method: it was highest on CICIoMT2024"),
       ('These differences are small, and we read them as CERTA matching the most accurate baselines rather than beating them.',
        'These differences are small. In short, CERTA matched the most accurate baselines: it was ahead of the default configurations on two datasets, by 0.0001 and 0.006, behind TabM on '
        'CICIoT2023, by 0.003, and behind a tuned random forest on CIC IIoT 2025 (0.787 against 0.793 on seed 0; Section 4.8). We do not claim that it is more accurate than the best baseline.'))

R_ = lambda m, ds, k="median": TB["ratio"][ds][m][k]                                        # noqa: E731
f1 = lambda x: f"{x:.0f}" if x >= 10 else (f"{x:.1f}" if x >= 1 else f"{x:.2f}")           # noqa: E731
three = lambda m: "1.0×, 1.15× and 2.2×" if m == "Ours-secure" else f"{f1(R_(m, DS[0]))}×, {f1(R_(m, DS[1]))}× and {f1(R_(m, DS[2]))}×"      # noqa: E731
d.edit(92 + S, ('On cost, CERTA needed 6.37, 2.66 and 3.32 µs per flow at batch 1024.',
                'On cost, CERTA needed 6.37, 2.66 and 3.32 µs per flow at batch 1024. Absolute costs varied by up to a factor of two between sessions (2.21–4.41 µs on CIC IIoT 2025), so we base '
                f'the comparison on ratios within a session (medians over seeds; Appendix Table A6). Relative to CERTA, one-vs-all XGBoost cost {three("XGBoost")}, CatBoost {three("CatBoost")}, the '
                f'reference expert {three("XGBvec")}, the MLP {three("MLP")}, the early-exit DNN {three("EarlyExit-DNN")} and a single decision tree {three("DecisionTree")}.'),
       ('the certified cascade then cut the cost by a further 2.8×, 5.3× and 5.2×.', f'the certified cascade then cut the cost by a further {three("XGBvec")}.'),
       ('the early-exit DNN (4.21 µs) and the MLP (6.08 µs) were cheaper, at macro-F1 0.699 and 0.707.',
        'the early-exit DNN was cheaper (4.21 µs, macro-F1 0.699) and the MLP cost the same (6.08 µs, ratio 0.99, macro-F1 0.707).'))
assert [round(R_("Ours-secure", x), 2) for x in DS] == [1.01, 1.15, 2.2]
B1S = {ds: ROWS[(ROWS.dataset == ds) & (ROWS.method == "Ours-secure")]["latency_b1_us"].median() for ds in DS}
B1C = {ds: ROWS[(ROWS.dataset == ds) & (ROWS.method == "Ours")]["latency_b1_us"].median() for ds in DS}
assert [round(B1C[x]) for x in DS] == [154, 142, 151], B1C
d.insert_after(92 + S, [d.para(T, 'The headline costs belong to the efficient policy. The secure policy, whose fast path never clears a flow as benign, reached the same macro-F1 (0.735, 0.804 and 0.787) at 6.36, 3.08 and '
    f'7.21 µs per flow, {three("Ours-secure")} the cost of the efficient policy. On CIC IIoT 2025, where 45% of the windows are benign and must all go to the slow path, the price is highest: '
    f'{R_("Ours-secure", DS[2]):.1f}× (range {R_("Ours-secure", DS[2], "min"):.1f}–{R_("Ours-secure", DS[2], "max"):.1f}) at batch 1024 and a median latency of {B1S[DS[2]]:.0f} µs instead of {B1C[DS[2]]:.0f} µs at batch 1, '
    'more than the expert alone needs at batch 1 (424 µs).')])
S += 1

# ============================================================ Section 4.2
SH = TB["shortfall"]
n1 = {k: v["not_1pct"] for k, v in SH.items()}
assert (n1[DS[0]], n1[DS[1]], n1[DS[2]]) == (7, 3, 35)
d.edit(109 + S, ('27 of 34 CICIoT2023 classes and 16 of 19 CICIoMT2024 classes were certified at the operator\'s 1% recall budget (the largest budgets were 4.8% and 7.3%),',
                 '27 of 34 CICIoT2023 classes and 16 of 19 CICIoMT2024 classes were certified at the operator\'s 1% recall budget (the largest budgets were 4.8% and 7.3%; BrowserHijacking, at 1.05%, '
                 'just misses it and is not counted),'),
       ('only the benign class was. There,', 'only the benign class was: 35 of 36 classes missed the requested budget. There,'))

# ============================================================ Section 4.7: Table 9 and what 1% would take
ex = {k: sorted(v["extra"].values()) for k, v in SH.items()}
rngx = lambda v: f"{int(np.median(v))} ({min(v)}–{max(v)})"  # noqa: E731
t9 = d.cells(136 + S)
W9 = {"CICIoT2023": DS[0], "CICIoMT2024": DS[1], "CIC IIoT 2025": DS[2], "ToN-IoT": "toniot"}
rows = [["Dataset", "Classes", "$ε_{k}$ = 1%", "<<1% not certified>>", "$ε_{k}$ > 5%", "$ε_{k}$ > 10%", "Median $ε_{k}$", "<<Further calibration flows per such class for 1%: median (range)>>",
         "Classes with expert recall < 0.5", "Lowest deployed recall (LB)"]]
for r in t9[1:]:
    k = W9[r[0]]
    miss = int(r[1]) - int(r[2])
    if k in SH:
        assert SH[k]["not_1pct"] == miss, (k, miss, SH[k]["not_1pct"])
    rows.append([r[0], r[1], r[2], f"<<{miss}>>", r[3], r[4], r[5], f"<<{rngx(ex[k])}>>" if k in SH else "[[pending]]", r[6], r[7]])
d.items[136 + S] = d.table2([1250, 720, 750, 900, 750, 780, 820, 1750, 1000, 1500], rows)
d.append(135 + S, 'Further calibration flows: 919 testing flows are needed per class for 1% (Table 12), minus the flows of the class in split B (median over seeds).')
d.edit(137 + S, ('only the benign class reached the 1% budget;', 'only the benign class reached the 1% budget (35 of 36 classes did not);'))
tot = sum(ex[DS[2]])
nb = np.median([sum(x) for x in CERT[DS[2]]["counts"]])
d.insert_after(134 + S, [d.para(T, '**What the requested 1% budget would take.** For small classes the budget follows from the class count and is not the operator\'s choice. The requested 1% could not be certified for '
    f'7 of 34 classes of CICIoT2023, 3 of 19 of CICIoMT2024, 35 of 36 of CIC IIoT 2025 and 4 of 10 of ToN-IoT. Table 12 gives the target: 919 testing flows per class. Table 9 translates it into further calibration '
    f'flows: {min(ex[DS[0]])}–{max(ex[DS[0]])} for each of the seven CICIoT2023 classes, up to {max(ex[DS[1]])} for the three CICIoMT2024 classes and {min(ex[DS[2]])}–{max(ex[DS[2]])} (median {int(np.median(ex[DS[2]]))}) for the 35 '
    f'CIC IIoT 2025 classes, about {round(tot, -2):,} labelled windows in total against {nb:,.0f} in split B; Appendix Table A2 lists the number for every class. These are lower limits: they hold when all of split B can '
    'serve as testing data. If the order is learned on half of B, as in two of the five starts, twice as many flows are needed (1,838), and with five-fold cross-fitting 1,149 (Section 4.9). For attacks that can be replayed in '
    'a testbed, such as floods and scans, more windows can be recorded on demand. For rare manual attacks this may be out of reach; the operator should then plan with the reported budget of the class, not with the requested one.')])
S += 1

# ============================================================ Section 4.9: Table 11
P11 = [("plugin_nominal", "Plug-in, nominal 1% budgets"), ("plugin_datadet", "Plug-in, CERTA's budgets"), ("hoeffding", "Plug-in with Hoeffding margin"),
       ("union_prefix", "Union bound over prefixes, one order"), ("union_own", "Union bound, budgets at its own level"), ("per_leaf", "Per-leaf Clopper–Pearson admission"),
       ("marginal_one", "Marginal LTT, one order (after [25])"), ("marginal_multi", "Marginal LTT, several orders (after [26])"), ("certa", "CERTA (multi-start LTT, Table 5)"),
       ("crossfit2", "<<CERTA, two-fold cross-fitting>>"), ("crossfit5", "<<CERTA, five-fold cross-fitting>>")]


def g11(ds, p, k, part="eval"):
    v = CERT[ds]["resplit"].get(p, [])
    return (100 * float(np.mean([x[part][k] for x in v]))) if v else float("nan")


NS = {ds: len(CERT[ds]["resplit"].get("certa", [])) for ds in DS}
print("re-split seeds available", NS)
rows = [["Procedure", ("CICIoT2023", 3), ("CICIoMT2024", 3), ("CIC IIoT 2025", 3)], [""] + ["Share", "<<Own>>", "<<Class>>"] * 3]
for p, lab in P11:
    r = [lab]
    for ds in DS:
        fmt = "<<{:.1f}>>" if NS[ds] == 5 else "[[{:.1f}]]"
        r += [("{:.1f}" if not p.startswith("cross") and NS[ds] == 5 else fmt).format(g11(ds, p, "share")), fmt.format(g11(ds, p, "v_own")), fmt.format(g11(ds, p, "v_rec_certa"))]
    rows.append(r)
i11 = 149 + S
assert d.cells(i11)[0][0] == "Procedure"
if all(v == 5 for v in NS.values()):                          # unchanged shares must reproduce the printed ones
    for r_old, (p, lab) in zip(d.cells(i11)[2:], P11):
        for j, ds in enumerate(DS):
            if abs(float(r_old[1 + 2 * j]) - g11(ds, p, "share")) > 0.051:
                print("share differs", p, ds, r_old[1 + 2 * j], g11(ds, p, "share"))
d.items[i11] = d.table2([3000] + [730, 700, 730] * 3, rows, header_rows=2, bold=())
MM = lambda p, k, part="eval": [g11(ds, p, k, part) for ds in DS]        # noqa: E731
lst = lambda v, n=1: f"{v[0]:.{n}f}%, {v[1]:.{n}f}% and {v[2]:.{n}f}%"  # noqa: E731
d.retail(148 + S, 'Share = mean fast-path share', 'Share = mean fast-path share (%). Own = % of re-splits in which a risk that the procedure itself claims to control exceeded its budget. Class = % of re-splits in which '
         'the recall loss of some class exceeded the budget at which CERTA certified it on the same calibration part.')
d.retail(150 + S, 'Plug-in with nominal budgets uses', 'Own risks: marginal LTT after [25], disagreement; after [26], miss and disagreement; all others, miss, disagreement and every per-class risk at their own budgets (plug-in: nominal 1% or '
         'CERTA\'s data-determined budgets); CERTA additionally the conditional miss risk. The per-class column is a common yardstick, not a claim of the marginal procedures.')

d.edit(146 + S, ('Every procedure is judged against the same budgets;', 'Every procedure is judged twice: against the risks and budgets that it claims to control itself, and against a common yardstick, the per-class budgets '
                 'at which CERTA was certified on the same calibration part;'))
d.edit(147 + S, ('the union bound certified 74.8%, 85.7% and 77.3% of the flows without a violation, with median per-class budgets of 1.0%, 1.0% and 4.0% (CERTA: 77.8%, 86.9% and 79.4% at 1.0%, 1.0% and 3.4%; Table 11), '
                 'so most of CERTA\'s advantage over it lies in the tighter budgets of small classes.',
                 f'the union bound certified {lst([g11(x, "union_own", "share") for x in DS])} of the flows without a violation of its own budgets, '
                 'with median per-class budgets of 1.0%, 1.0% and 4.0%. On the same re-splits CERTA certified 77.8%, 86.7% and '
                 '78.3% at 1.0%, 1.0% and 3.4%. Multi-start testing and the feasibility pass thus buy one to three points of fast-path share over a union bound, and tighter budgets for small classes; the larger gain of 11 points '
                 'over plain fixed-sequence testing (Table 6) is specific to CIC IIoT 2025.'))
mo, mm = MM("marginal_one", "v_own"), MM("marginal_multi", "v_own")
po, pm = MM("marginal_one", "v_own", "pool"), MM("marginal_multi", "v_own", "pool")
co, cm = MM("marginal_one", "v_rec_certa"), MM("marginal_multi", "v_rec_certa")
d.retail(147 + S, 'The marginal procedures certified more flows than CERTA (82–93%)',
         f'The marginal procedures of [25,26] are valid for what they claim. Judged against their own marginal risks, they exceeded a budget in {lst(mo)} (one order) and {lst(mm)} (several orders) of the re-splits. Rates above '
         'the nominal 5%, found mainly for the single order, which is tested at the full level δ, come from the sampling noise of the evaluation part: measured on the whole pool from which the calibration parts are drawn, the rates were '
         f'{lst(po)} and {lst(pm)}. They certified more flows than CERTA (82–93%) because they leave the recall of single classes open: they exceeded a per-class budget of CERTA in {lst(co)} (one order) and {lst(cm)} '
         '(several orders) of the re-splits. This is expected by construction, not a defect of those procedures, and it is the reason why CERTA tests the class-conditional risks.')

# -- cross-fitting
SW = {k: js(f"swap_{k}.json") for k in DS[:2]}
pt = lambda p, k, ds=DS[2]: np.array([x[k] for x in CERT[ds]["point"][p]], float)  # noqa: E731
sw = lambda ds, k, w="point", p="swap": float(np.mean([x[k] for x in SW[ds][w][p]])) if SW[ds] else float("nan")  # noqa: E731
okS = all(v and len(v["point"]["swap"]) == 5 for v in SW.values())
q = (lambda t: t) if okS else (lambda t: f"[[{t}]]")
d.insert_after(147 + S, [d.para(T, '**Reusing the calibration data.** Split B limits the budgets of small classes, and a start that learns its order on one half of B can test on the other half only. Two forms of cross-fitting use the data '
    'better (Appendix Table A7). Where A and B are random parts of one pool (CICIoT2023 and CICIoMT2024), they can swap roles: one order is learned on A and tested on B, the other is learned on B and tested on A, each at level δ/2. '
    + q(f'This certified {sw(DS[0], "at_1pct"):.0f} instead of 27 of 34 and {sw(DS[1], "at_1pct"):.0f} instead of 16 of 19 classes at the requested 1%, at a fast-path share of {100 * sw(DS[0], "share"):.1f}% and {100 * sw(DS[1], "share"):.1f}% '
        '(against 77.8% and 86.9%).') +
    ' On CIC IIoT 2025 the swap is not valid, because split A comes from the earlier period and is not a sample of the traffic to which the certificate refers. There, we divided B at random into K folds, learned an order on split A plus one fold, '
    'tested it on the other K − 1 folds at level δ/K, and repeated this for every fold. In both schemes each order is independent of its testing data, so Proposition 1 holds with K starts instead of five. With K = 5, the median budget '
    f'fell from {100 * pt("certa", "median").mean():.1f}% to {100 * pt("crossfit5", "median").mean():.1f}%, and the number of classes with a budget above 10% from 11 to {pt("crossfit5", "gt10").mean():.0f}, at nearly the same fast-path share '
    f'({100 * pt("crossfit5", "share").mean():.1f}% against {100 * pt("certa", "share").mean():.1f}%); with K = 2 the median was {100 * pt("crossfit2", "median").mean():.1f}% and the share {100 * pt("crossfit2", "share").mean():.1f}%. Still, only the benign class '
    'reached 1%: no reuse of 25,510 windows gives each of 36 classes 919 testing flows. Cross-fitting was evaluated after the main results were known and with the expert as slow path. We therefore keep the pre-specified procedure for the '
    'headline results and recommend cross-fitting for new deployments, five-fold where calibration flows of a class are scarce.')])
S += 1

# ============================================================ Section 4.10: conditional risk at other attack shares, Table 13
BR = TB["baserate"]
br = lambda pa, k: [100 * BR[ds][pa][k] for ds in DS]  # noqa: E731
ca = [100 * BR[ds]["bench"]["cond_miss_attacks"] for ds in DS]
d.edit(155 + S, ('The conditional certificate ', 'Table 13 also gives the realised conditional risk. At the attack share of the benchmarks it is far below its certified budget of 0.2%. At lower attack shares it grows, although the exit set does not '
                 f'change, because the expert\'s own false alarms then make up a growing part of the flagged traffic, and these are mainly what the fast path clears: at an attack share of 1%, it cleared {br("0.01", "cond_miss")[0]:.2f}%, {br("0.01", "cond_miss")[1]:.1f}% and '
                 f'{br("0.01", "cond_miss")[2]:.1f}% of all flagged flows, but only {ca[0]:.3f}%, {ca[1]:.3f}% and {ca[2]:.3f}% of the flagged *attack* flows, the same share as in the benchmarks. A gateway with rare attacks should therefore re-certify '
                 '$R_{miss|A}$ on its own unlabelled traffic rather than transfer a certificate obtained on attack-dominated data. If the marginal miss budget is dropped altogether, the conditional certificate '),
       (' of Section 3.3 keeps the bound fixed at almost the same fast-path share as the marginal one on CICIoMT2024 and CIC IIoT 2025;', ' alone gives almost the same fast-path share on CICIoMT2024 and CIC IIoT 2025;'))
t13 = d.cells(157 + S)
f2 = lambda v: f"{v:.3f}" if v < 0.1 else (f"{v:.2f}" if v < 1 else f"{v:.1f}")  # noqa: E731
rows = [["Attack share $π_{A}$", "Implied bound $ε_{miss}/π_{A}$", "<<Realised $R_{miss|A}$, all flagged flows>>", "Efficient policy", "Secure policy", "Conditional <<only,>> $R_{miss|A}$ ≤ 1%"]]
for r, pa in zip(t13[1:], ("bench", "0.1", "0.01", "0.001")):
    v = br(pa, "cond_miss")
    rows.append([r[0], r[1], "<<" + " / ".join(f2(x) for x in v) + "%>>" + ("\n~<<(certified: ≤ 0.2%)>>" if pa == "bench" else ""), r[2], r[3], r[4]])
d.items[157 + S] = d.table2([1250, 1350, 1700, 1750, 1650, 1767], rows)
d.append(156 + S, 'Realised $R_{miss|A}$ = share of expert-flagged flows that the efficient fast path clears as benign on the reweighted test split.')
d.append(158 + S, f'Among the expert-flagged flows that are attacks, the cleared share is {ca[0]:.3f}%, {ca[1]:.3f}% and {ca[2]:.3f}% at every attack share. Last column: the marginal miss budget is dropped and only the conditional risk is tested, at 1%.')

exec(open(os.path.join(HERE, "part2b_conflict.py"), encoding="utf-8").read())

# ============================================================ Table A2: calibration flows and shortfall
iA2 = [k for k, it in enumerate(d.items) if it.startswith("<w:tbl>") and d.cells(k)[0][:3] == ["Dataset", "Class", "εk"]][0]
a2 = d.cells(iA2)
rows = [["Dataset", "Class", "<<Flows in B>>", "$ε_{k}$", "<<Further flows for 1%>>", "Loss", "Expert recall", "With expert slow path", "Deployed recall", "LB"]]
cur = None
for r in a2[1:]:
    cur = W9.get(r[0], cur)
    v = SH[cur]
    k = v["classes"].index(r[1])
    e = v["eps"][k]
    p1 = f"{100 * e:.1f}%"
    assert p1 == r[2], (r, p1)
    p2 = f"<<{100 * e:.2f}%>>" if 0.01 + 1e-9 < e < 0.0105 + 5e-4 else r[2]
    rows.append([r[0], r[1], f"<<{v['n_cal_b'][k]:,.0f}>>", p2, f"<<{v['extra'][r[1]]:,}>>" if r[1] in v["extra"] else "<<—>>"] + r[3:])
d.items[iA2] = d.table2([1150, 2050, 800, 750, 950, 750, 850, 1000, 950, 750], rows, left_cols=(0, 1))
d.append(iA2 - 1, 'Flows in B = calibration-B flows of the class (median over seeds). Further flows for 1% = 919 minus that number, for classes that were not certified at the requested 1% (a lower limit; see Section 4.7).')

# ============================================================ new appendix tables A6 (cost ratios) and A7 (cross-fitting)
LAB = {"XGBoost": "XGBoost", "LightGBM": "LightGBM", "CatBoost": "CatBoost", "RandomForest": "Random forest", "DecisionTree": "Decision tree", "MLP": "MLP", "TabM": "TabM", "RealMLP": "RealMLP",
       "EarlyExit-DNN": "Early-exit DNN", "TwoStage-DT-Ens": "Two-stage DT→ensemble", "Ours-secure": "CERTA, secure policy", "XGBvec": "Reference expert (vector-leaf XGBoost)"}
g3 = lambda x: f"{x:.0f}" if x >= 100 else (f"{x:.1f}" if x >= 10 else f"{x:.2f}")  # noqa: E731
rowsA6 = [["Method"] + [DSN[x] for x in DS]] + [[l] + [f"{g3(R_(m, x))}× ({g3(R_(m, x, 'min'))}–{g3(R_(m, x, 'max'))})" for x in DS] for m, l in LAB.items()]
new = lambda rows: [[(f"<<{c}>>" if isinstance(c, str) else (f"<<{c[0]}>>", c[1])) if c else c for c in r] for r in rows]  # noqa: E731
cf = lambda ds, p, k, n=1, f=100: f"{f * pt(p, k, ds).mean():.{n}f}"  # noqa: E731
rowsA7 = [["Dataset", "Procedure (tests; level per test)", "Fast path %", "ΔF1 vs expert", "Classes at 1%", "$ε_{k}$ > 5%", "$ε_{k}$ > 10%", "Median $ε_{k}$", "Violations, evaluation part / pool (%)"]]
for ds in DS:
    rowsA7.append([DSN[ds], "CERTA as reported (5; δ/5)", cf(ds, "certa", "share") + f" ± {100 * pt('certa', 'share', ds).std(ddof=1):.1f}", f"{pt('certa', 'dF1_expert_slow', ds).mean():+.4f}", cf(ds, "certa", "at_1pct", 0, 1),
                   cf(ds, "certa", "gt5", 0, 1), cf(ds, "certa", "gt10", 0, 1), cf(ds, "certa", "median") + "%", f"{g11(ds, 'certa', 'v_own'):.1f} / {g11(ds, 'certa', 'v_own', 'pool'):.1f}"])
    if ds in SW and SW[ds]:
        w = SW[ds]
        P = lambda k: np.array([x[k] for x in w["point"]["swap"]], float)  # noqa: E731
        med = np.mean([100 * np.median(list(x["eps"].values())) for x in w["point"]["swap"]])
        rowsA7.append(["", "A and B swap roles (2; δ/2)", f"{100 * P('share').mean():.1f} ± {100 * P('share').std(ddof=1):.1f}", f"{P('dF1').mean():+.4f}", f"{P('at_1pct').mean():.0f}", f"{P('gt5').mean():.0f}",
                       f"{P('gt10').mean():.0f}", f"{med:.1f}%", f"{100 * sw(ds, 'viol', 'resplit'):.1f} / {100 * sw(ds, 'viol_pool', 'resplit'):.1f}"])
    for K, p in ((2, "crossfit2"), (5, "crossfit5")):
        rowsA7.append(["", f"{K}-fold cross-fitting within B ({K}; δ/{K})", cf(ds, p, "share") + f" ± {100 * pt(p, 'share', ds).std(ddof=1):.1f}", f"{pt(p, 'dF1_expert_slow', ds).mean():+.4f}", cf(ds, p, "at_1pct", 0, 1),
                       cf(ds, p, "gt5", 0, 1), cf(ds, p, "gt10", 0, 1), cf(ds, p, "median") + "%", f"{g11(ds, p, 'v_own'):.1f} / {g11(ds, p, 'v_own', 'pool'):.1f}"])
iEnd = d.find("References") - 1
d.items[iEnd + 1:iEnd + 1] = [
    d.caption('**Table A6.** Cost relative to CERTA (efficient policy) at batch 1024, measured within the same timing session: median (minimum–maximum) of the five per-seed ratios. Values below 1 are cheaper than CERTA.'),
    d.table2([3400, 2000, 2000, 2000], new(rowsA6)),
    d.footer('The within-session ratios remove differences between machines. TabM on three CICIoT2023 seeds was timed in a separate session (Section 3.10); its ratios there are not paired.'),
    d.caption('**Table A7.** Reusing the calibration data (means over five seeds; reference expert as slow path). Violations: % of re-splits (200 per seed; for the swap, 100 and 40 per seed on CICIoMT2024 and CICIoT2023, with A, B and test '
              're-partitioned) in which a certified risk exceeded its budget on the evaluation part, as in Table 5, and on the whole pool from which the parts are drawn.'),
    d.table2([1200, 2650, 1050, 900, 800, 700, 750, 800, 1350], new(rowsA7), left_cols=(0, 1)),
    d.footer('Within-B folds: the order is learned on split A plus one fold of B and tested on the remaining folds. The guarantee concerns the risk under the deployment distribution, which the whole pool approximates; the evaluation part adds '
             'its own sampling noise, mostly from small classes. The expert configuration was chosen on split A of seed 0, so for that seed the test on A in the swap is not strictly independent of the model.')] + CONFLICT_TABLE

# ============================================================ Table 5 note, Table A1 secure rows, limitation (iii)
vv = {ds: round(10 * g11(ds, "certa", "v_own")) for ds in DS if NS[ds] == 5}                 # violations per 1,000 re-splits
print("violations per 1,000 with the conditional risk included:", vv, "conditional:", {ds: g11(ds, "certa", "v_cond") for ds in DS})
i = d.find('Table 5.')
d.append(i, 'The conditional miss risk (budget 0.2% of the flagged flows) is among the certified risks and was not exceeded in any of the 3,000 re-splits with all calibration flows.')
assert all(g11(ds, "certa", "v_cond") == 0 for ds in DS)
iA1 = d.find("Table A1.") + 1
tb = d.items[iA1]
trs = re.findall(r'<w:tr[ >].*?</w:tr>', tb, flags=re.S)
k_ = 0
for r in trs:
    c = [d.text(x) for x in re.findall(r'<w:tc>.*?</w:tc>', r, flags=re.S)]
    if c[1] != "CERTA":
        continue
    v = ROWS[(ROWS.dataset == DS[k_]) & (ROWS.method == "Ours-secure")]
    o = ROWS[(ROWS.dataset == DS[k_]) & (ROWS.method == "Ours")]
    fm = lambda q: [f"{q.mcc.mean():.3f}", f"{100 * q.benign_fpr.mean():.2f}", f"{100 * q.attack_miss_rate.mean():.2f}", f"{q.latency_b1_us.median():.0f}", sig(q.us_per_flow_natural.mean()), f"{q.size_bytes.mean() / 1024:,.0f}"]  # noqa: E731
    assert fm(o) == c[2:], (fm(o), c[2:])                       # same formulas as the printed CERTA row
    new_ = ["", "CERTA, secure policy"] + fm(v)
    r2 = re.sub(r' w14:(paraId|textId)="\w+"', '', r)
    cs = re.findall(r'<w:tc>.*?</w:tc>', r2, flags=re.S)
    r3 = r2
    for x, t in zip(cs, new_):
        ppr = re.search(r'<w:p(?: [^>]*)?>(<w:pPr>.*?</w:pPr>)?', x, flags=re.S).group(1) or ''
        sz = re.search(r'<w:sz w:val="(\d+)"/>', x)
        body = d.runs(t, sz=int(sz.group(1)) if sz else 16) if t else ''
        r3 = r3.replace(x, re.sub(r'<w:p[ >].*</w:p>', lambda _: f'<w:p>{ppr}{body}</w:p>', x, flags=re.S), 1)
    tb = tb.replace(r, r + r3, 1)
    k_ += 1
assert k_ == 3
d.items[iA1] = tb
