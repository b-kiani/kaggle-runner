# ============================================================ Section 4.10: conflicting vectors, correlated windows
BL = js("blocks_scenario.json")
bk = CERT[DS[2]]["blocks"]
CF = {ds: js(f"conflict_{ds}.json") for ds in DS[1:]}
CONFLICT_LIM = ""
cm_ = lambda ds, mode, k, sub=None, sub2=None: np.array([(r[k] if sub is None else (r["rows"][sub][k] if sub2 is None else None)) for r in CF[ds][mode]], float)  # noqa: E731
rw_ = lambda ds, mode, k: np.array([r["rows"][k] for r in CF[ds][mode]], float)  # noqa: E731
rc_ = lambda ds, mode, k: np.array([r["rows"]["row_certificate"][k] for r in CF[ds][mode]], float)  # noqa: E731
MODE = {"removed": "Removed (control run)", "majority": "Kept, majority label", "class": "Kept, class \"conflict\""}
ready = {ds: bool(CF[ds]) and all(len(CF[ds].get(m, [])) == 5 for m in MODE) for ds in CF}
rowsA9 = [["Dataset", "Conflicting vectors", "Share of test vectors %", "Classes at 1%", "$ε_{k}$ > 10%", "Fast path %", "Macro-F1 expert / CERTA", "Viol. %", "Rows: fast path %", "Rows: macro-F1 expert / CERTA", "Rows: viol. %"]]
for ds in CF:
    for k, (m, lab) in enumerate(MODE.items()):
        if not CF[ds] or not CF[ds].get(m):
            rowsA9.append([DSN[ds] if k == 0 else "", lab] + ["–"] * 9)
            continue
        c = lambda key: cm_(ds, m, key)  # noqa: E731
        cl = CF[ds][m][0]["classes"]
        r = [DSN[ds] if k == 0 else "", lab, ("< 0.01" if c('conflicting_share_test').mean() < 1e-4 else f"{100 * c('conflicting_share_test').mean():.1f}") if m != "removed" else "0", f"{c('at_1pct').mean():.0f} of {cl}", f"{c('gt10').mean():.0f}",
             f"{100 * c('share').mean():.1f} ± {100 * c('share').std(ddof=1):.1f}", f"{c('f1_expert_nonconf').mean():.3f} / {c('f1_certa_nonconf').mean():.3f}", f"{100 * c('viol').mean():.1f}"]
        if m == "class":
            r += ["–", "–", "–"]
        else:
            r += [f"{100 * rc_(ds, m, 'share').mean():.1f}", f"{rw_(ds, m, 'f1_expert').mean():.3f} / {rw_(ds, m, 'f1_certa').mean():.3f}", f"{100 * rc_(ds, m, 'viol').mean():.1f}"]
        rowsA9.append(r)
CONFLICT_TABLE = [
    d.caption('**Table A9.** Label-conflicting vectors removed (as in the main study) and kept, on CICIoMT2024 and CIC IIoT 2025 (means over five seeds; the whole pipeline was retrained on CPU for every row, so the control run differs slightly from the main study). Unique vectors: each distinct vector counts once. '
              'Rows: calibration-B and test vectors are expanded to the raw rows that carry them, each with its own label, and the certificate is computed on a random half of these rows. Viol.: re-splits (100 per seed on unique vectors, 20 on raw rows) in which a certified risk exceeded its budget.'),
    d.table2([1230, 1350, 820, 830, 680, 1050, 1230, 620, 800, 1200, 650], [[f"<<{c}>>" if c and all(ready.values()) else (f"[[{c}]]" if c else c) for c in r] for r in rowsA9], left_cols=(0, 1)),
    d.footer('Macro-F1 on unique vectors is computed on the non-conflicting test vectors, so that the three rows of a dataset are compared on the same kind of flows; on raw rows it includes the conflicting rows with their own labels. CIC IIoT 2025: only one of the 27 conflicting '
             'vectors lies in the later period, so the conflict class cannot be certified or evaluated there. CICIoMT2024: the control run also removes 9,180 vectors (0.4%) whose labels conflict only between the official training and test files; the preparation of the main study compared labels within each file set and kept them.')]

i = d.find("Table 14.") - 1
corr = ('**Correlated windows.** Proposition 1 assumes i.i.d. flows, but consecutive windows of a scenario are correlated, and random re-splits place neighbouring windows on both sides. We therefore repeated the re-splits of Table 5 on '
        'CIC IIoT 2025 with contiguous blocks of windows. With every scenario cut into 20, 10, 4 or 2 blocks, '
        f'{100 * bk["20"]["v_own"]:.1f}%, {100 * bk["10"]["v_own"]:.1f}%, {100 * bk["4"]["v_own"]:.1f}% and {100 * bk["2"]["v_own"]:.1f}% of 1,000 re-splits violated a budget (0.1% with single windows). When whole scenarios were held out '
        f'({BL["per_seed"][0]["scenarios"]} scenarios with a median of {BL["per_seed"][0]["median_windows"]:.0f} windows; seven classes have only one scenario), the fast-path share fell to {100 * BL["share"]:.1f}% and {100 * BL["v_any"]:.1f}% of the re-splits violated '
        f'a budget, more than the nominal 5%: {100 * BL["v_rec"]:.1f}% a per-class, {100 * BL["v_cons"]:.1f}% the disagreement and {100 * BL["v_miss"]:.1f}% the miss budget. The certificate thus tolerates correlation inside the sessions on which it was '
        'calibrated, but it does not extend to unseen scenarios. Flows of one capture session in the other two datasets are correlated in the same way; for CICIoMT2024, the capture-level split of Section 4.11 is the corresponding test, and the guarantee did not transfer there either. '
        'Calibration flows should therefore come from as many sessions as possible.')
exec(open(os.path.join(HERE, "part2c_conflict_text.py"), encoding="utf-8").read())
d.items[i + 1:i + 1] = [d.para(T, conf), d.para(T, corr)]
