# ============================================================ Sections 3.6, 4.6 and 4.12
EV = js("evasion.json") or {}
IOT_NOTE = ""
FULL5 = {ds: len(EV.get(ds, {}).get("seeds", [])) == 5 for ds in DS}


def er(ds, st, m, a, t, k="mean"):
    v = EV.get(ds, {}).get("rates", {}).get(f"{st}|{m}|{a}|{t}")
    return None if v is None else 100 * v[k]


i = d.find("Benign exit leaves are an evasion surface")
d.append(i, 'The secure policy closes this one path. It does not make the slow path robust, which is itself a learned model (Section 4.12).')

i = d.find("Table 8. ")
d.append(i, 'The attack targets the tree of CERTA only; Table 16 reports an attack on the complete detector.')
i = d.find("Benign exit leaves are axis-aligned boxes")
d.edit(i, ('The secure policy, whose fast path never clears a flow, capped the attack at 8.2%, 11.5%, 30.9% even at ',
           'Against the secure policy, whose fast path never clears a flow, the same projections succeeded in at most 8.2%, 11.5% and 30.9% of cases, even at '),
       (', because the projected flows must also fool the slow path.', '. This is not a cap on evasion: the projections are aimed at the tree, and the slow path was not attacked. Section 4.12 attacks the complete detector, slow path '
        'included, and there the secure policy is evaded as well.'),
       ('so these numbers compare the two policies rather than measuring absolute robustness.', 'so these numbers describe one attack on the tree under two policies and are not a measure of robustness.'))
i = d.find("The headline fast-path shares and costs of Table 3")
d.edit(i, ('belong to the efficient policy, which is the evadable one; where an adaptive attacker is expected, the secure-policy numbers of Table 8 and Table 6 apply. The certificate gives no protection against such an attacker.',
           'belong to the efficient policy. The secure policy removes the cheapest attack, a walk to the nearest benign exit leaf, at the cost given in Section 4.1. Neither the secure policy nor the certificate protects against an adaptive attacker.'),
       ('Section 4.12 compares this evasion with that of a standalone decision tree, one-vs-all XGBoost and the reference expert under the same perturbation budget,',
        'Section 4.12 runs one and the same attack against the complete CERTA pipeline under both policies, the reference expert that it replaces, a standalone decision tree and one-vs-all XGBoost,'))

# ------------------------------------------------------------ Section 4.12
i = d.find("Table 8 has no point of comparison")
d.retail(i, 'Table 8 has no point of comparison', 'Table 8 covers only CERTA and only an attack on its tree. Table 16 therefore compares all models under **the same attack**, a score-guided random search that treats the complete detector as a black box. From the current '
         'point, each of 20 steps draws 50 candidates within the bound $τ$ (largest shift per feature, in standard deviations) and keeps the one with the highest benign score; the attack succeeds as soon as a candidate is labelled '
         'benign. It uses at most 1,000 queries per flow and the same 2,000 attack flows per seed and the same random numbers for every model: the standalone decision tree and default one-vs-all XGBoost of Table 3, the reference expert, and '
         'the full CERTA pipeline (tree, exit set and specialist) under the efficient and the secure policy. The benign score of CERTA is that of the path that answers the flow: the benign fraction of the exit leaf or the benign probability of '
         'the specialist. We ran CERTA a second time with the expert\'s benign probability as guide, and we also list the projection attack of Table 8, because the tree\'s structure is known to a white-box attacker; "strongest" counts a flow as evaded if '
         'any of these attacks succeeded. Perturbations were then restricted to what an attacker can change in real traffic: only timing, size, rate, TTL and window features may move; sizes and durations may only grow (padding, '
         'delay); protocol and flag indicators are fixed because the attack needs them; and derived statistics such as variance, covariance and magnitude are left unchanged [85–88]. This approximates problem-space evasion but does not '
         'reproduce it, because unchanged derived statistics can leave a window internally inconsistent.')
TS = (0.1, 0.5, 2.0)
e0 = lambda v: "–" if v is None else (f"{v:.0f}")  # noqa: E731


def trip(ds, st, m, a):
    t = " / ".join(e0(er(ds, st, m, a, x)) for x in TS)
    return f"<<{t}>>" if FULL5[ds] else f"[[{t}]]"


R16 = [("**Same attack on every model (query)**", None, None), ("Decision tree", "decision_tree", "query"), ("XGBoost (τ = 0.5, 2 only)", "xgboost", "query"), ("Reference expert", "expert", "query"),
       ("CERTA, efficient", "certa_efficient", "query"), ("CERTA, secure", "certa_secure", "query"),
       ("**Strongest of all attacks**", None, None), ("Reference expert", "expert", "strongest"), ("CERTA, efficient", "certa_efficient", "strongest"), ("CERTA, secure", "certa_secure", "strongest"),
       ("**Projection onto benign leaves only**", None, None), ("Decision tree (own leaves)", "decision_tree", "proj"), ("XGBoost (transfer from CERTA's tree)", "xgboost", "proj"),
       ("Reference expert (transfer from CERTA's tree)", "expert", "proj"), ("CERTA, efficient", "certa_efficient", "proj"), ("CERTA, secure", "certa_secure", "proj")]
rows = [["<<Model>>", ("CICIoT2023", 2), ("CICIoMT2024", 2), ("CIC IIoT 2025", 2)], [""] + ["Free", "Realis."] * 3]
for lab, m, a in R16:
    if m is None:
        rows.append([(f"<<{lab}>>", 7)])
    else:
        rows.append([f"<<{lab}>>"] + [trip(ds, st, m, a) for ds in DS for st in ("free", "realisable")])
i = [k for k, it in enumerate(d.items) if it.startswith("<w:tbl>") and d.cells(k)[0][0] == "Model (attack)"][0]
d.items[i] = d.table2([2300, 1220, 1130, 1220, 1130, 1220, 1130], rows, header_rows=2, borders_after=(7, 11))
d.retail(i - 1, ' Share of attack flows (%) labelled benign', ' Share of attack flows (%) labelled benign at $τ$ = 0.1 / 0.5 / 2 (mean over five seeds, 2,000 flows per seed), in unconstrained feature space (free) and under realisable perturbations. Rows in the first block '
         'were obtained with the identical attack and are directly comparable.')
d.replace(i + 1 if False else d.text(d.items[i + 1])[:40], 'Strongest = union of the query attack, the query attack guided by the expert\'s score (CERTA only) and the projections. Dash: not run. Appendix Table A8 gives the differences between CERTA and its expert for every $τ$.')
d.items[i + 1] = d.items[i + 1]

exec(open(os.path.join(HERE, "part3b_evasion_text.py"), encoding="utf-8").read())

# ------------------------------------------------------------ appendix Table A8
sg = lambda v, s: f"{100 * v:+.1f} ± {100 * s:.1f}".replace("-", "−")  # noqa: E731
rows = [["Perturbations", "$τ$"] + sum([[(DSN[ds], 3)] for ds in DS], []), ["", ""] + ["Expert (%)", "Efficient − expert", "Secure − expert"] * 3]
for st, nm in (("free", "Unconstrained"), ("realisable", "Realisable")):
    for k, t in enumerate((0.05, 0.1, 0.25, 0.5, 2.0)):
        r = [nm if k == 0 else "", f"{t:g}"]
        for ds in DS:
            x = er(ds, st, "expert", "query", t)
            pr = EV.get(ds, {}).get("paired", {})
            a, b = pr.get(f"{st}|certa_efficient|query|{t}"), pr.get(f"{st}|certa_secure|query|{t}")
            w = (lambda s: s) if FULL5[ds] else (lambda s: f"[[{s}]]")
            r += [w("–" if x is None else f"{x:.1f}")] + [w("–" if v is None else sg(v["diff"], v["sd"])) for v in (a, b)]
        rows.append(r)
nw = lambda c: (f"<<{c}>>" if not c.startswith("[[") else c) if c else c  # noqa: E731
rows = [[(nw(c[0]), c[1]) if isinstance(c, tuple) else nw(c) for c in r] for r in rows]
TABLE_A8 = [d.caption('**Table A8.** The same query attack on CERTA and on the reference expert that it replaces: share of attack flows evaded for the expert, and difference in percentage points for the two CERTA policies (mean ± s.d. of the '
                      'paired per-seed differences, five seeds). Positive values: CERTA is easier to evade.'),
            d.table2([1250, 500] + [780, 1010, 1010] * 3, rows, header_rows=2, borders_after=(6,))]
iEnd = d.find("References") - 1
d.items[iEnd + 1:iEnd + 1] = TABLE_A8
