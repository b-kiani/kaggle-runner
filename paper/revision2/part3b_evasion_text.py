P_ = lambda ds, st, pol, t: EV[ds]["paired"][f"{st}|certa_{pol}|query|{t}"]                     # noqa: E731
pd_ = lambda ds, st, pol, t: f"{abs(100 * P_(ds, st, pol, t)['diff']):.1f} ± {100 * P_(ds, st, pol, t)['sd']:.1f}"  # noqa: E731
E_ = lambda ds, st, m, t, a="query": er(ds, st, m, a, t)                                       # noqa: E731
TT = (0.05, 0.1, 0.25, 0.5, 2.0)
A0, A1, A2 = DS
fd = {(ds, pol): max(TT, key=lambda t: P_(ds, "free", pol, t)["diff"]) for ds in DS for pol in ("efficient", "secure")}      # tau of the largest gap
rl_eff = [100 * P_(ds, "realisable", "efficient", t)["diff"] for ds in DS for t in TT]
rl_sec = {(ds, t): 100 * P_(ds, "realisable", "secure", t)["diff"] for ds in DS for t in TT}
print("largest gaps", {k: (v, round(100 * P_(k[0], "free", k[1], v)["diff"], 1)) for k, v in fd.items()})
print("realisable efficient range", round(min(rl_eff), 1), round(max(rl_eff), 1), "secure", {k: round(v, 1) for k, v in rl_sec.items()})
at2 = [E_(ds, "free", m, 2.0) for ds in DS for m in ("xgboost", "expert", "certa_efficient", "certa_secure")]
print("tau 2 free range", min(at2), max(at2))

i = d.find("The cascade does not make the detector easier to evade")
t0, t1, t2 = (fd[(ds, "efficient")] for ds in DS)
assert all(P_(ds, "free", "efficient", fd[(ds, "efficient")])["diff"] > 0 for ds in DS)
d.replace("The cascade does not make the detector easier to evade",
    '**The cascade is easier to evade than the expert it replaces.** In unconstrained feature space and under the same attack, the efficient policy was evaded more often than the expert on every dataset at some perturbation size below $τ$ = 2 '
    f'(Appendix Table A8). The largest gaps were {pd_(A2, "free", "efficient", t2)} percentage points at $τ$ = {t2:g} on CIC IIoT 2025 ({E_(A2, "free", "certa_efficient", t2):.1f}% against {E_(A2, "free", "expert", t2):.1f}% of flows), '
    f'{pd_(A1, "free", "efficient", t1)} points at $τ$ = {t1:g} on CICIoMT2024 ({E_(A1, "free", "certa_efficient", t1):.1f}% against {E_(A1, "free", "expert", t1):.1f}%) and {pd_(A0, "free", "efficient", t0)} points at $τ$ = {t0:g} on CICIoT2023 '
    f'({E_(A0, "free", "certa_efficient", t0):.1f}% against {E_(A0, "free", "expert", t0):.1f}%{IOT_NOTE}). At $τ$ = 2, XGBoost, the expert and both policies were all evaded in {min(at2):.0f}–100% of the flows. A plausible reason is that an attacker of the cascade has more targets: '
    'benign exit leaves, which are boxes without a margin, and a specialist that was trained on far fewer flows than the expert. On CICIoT2023, where the efficient policy has no benign exit leaves in four of the five seeds, the gap must come from the specialist; it appeared only at $τ$ = 0.5 and varied between seeds.')
i = d.find("The cascade is easier to evade than the expert it replaces.")
d.items[i + 1:i + 1] = [
    d.para(T, f'**The secure policy does not remove this weakness.** It looks robust under the projection attack of Table 8 ({min(er(ds, "free", "certa_secure", "proj", 0.5) for ds in DS):.0f}–{max(er(ds, "free", "certa_secure", "proj", 0.5) for ds in DS):.0f}% at $τ$ = 0.5), but under the '
        f'query attack at the same bound it was evaded in {E_(A0, "free", "certa_secure", 0.5):.0f}%, {E_(A1, "free", "certa_secure", 0.5):.0f}% and {E_(A2, "free", "certa_secure", 0.5):.0f}% of the flows. Closing the benign exits helped against small perturbations on CIC IIoT 2025 '
        f'({E_(A2, "free", "certa_secure", 0.05):.1f}% against {E_(A2, "free", "certa_efficient", 0.05):.1f}% for the efficient policy at $τ$ = 0.05, but {E_(A2, "free", "expert", 0.05):.1f}% for the expert), made little difference on CICIoMT2024, and none on CICIoT2023, where the '
        'efficient policy has hardly any benign exit leaves to begin with. The low numbers of the secure policy in Table 8 reflect a weak attack and should not be read as robustness.'),
    d.para(T, '**Realisable perturbations.** When only realisable changes were allowed, all models were evaded less often. The difference between the efficient policy and the expert then had no consistent sign '
        f'({min(rl_eff):+.1f} to {max(rl_eff):+.1f} points over datasets and values of $τ$) and was mostly within the spread between seeds. '.replace("-", "−") +
        f'The secure policy was evaded more often than the expert on CICIoMT2024 (by {pd_(A1, "realisable", "secure", 0.5)} points at $τ$ = 0.5) and slightly more often on CIC IIoT 2025 (by {pd_(A2, "realisable", "secure", 0.5)} points). At $τ$ = 2, '
        f'the expert was still evaded in {E_(A0, "realisable", "expert", 2.0):.0f}%, {E_(A1, "realisable", "expert", 2.0):.0f}% and {E_(A2, "realisable", "expert", 2.0):.0f}% of the flows and the efficient policy in {E_(A0, "realisable", "certa_efficient", 2.0):.0f}%, '
        f'{E_(A1, "realisable", "certa_efficient", 2.0):.0f}% and {E_(A2, "realisable", "certa_efficient", 2.0):.0f}%.'),
    d.para(T, 'We conclude that replacing the expert by the cascade adds evasion risk in unconstrained feature space, that neither operating mode is a defence, and that the certificate, which concerns flows drawn from the calibration distribution, says nothing about an adaptive attacker. A stronger '
        'attack may exist for every model, so all numbers are lower limits. Where adaptive attackers are expected, CERTA needs a separate defence, for example adversarial training of the tree and the specialist or a random audit of fast-path decisions by the expert; we have not evaluated either.')]
