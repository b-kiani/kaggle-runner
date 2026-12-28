mx = {pol: max(100 * P_(ds, st, pol, t)["diff"] for ds in DS for st in ("free", "realisable") for t in TT) for pol in ("efficient", "secure")}
print("max gap over everything", mx)
ME, MS = f"{mx['efficient']:.0f}", f"{mx['secure']:.0f}"
EV_ABS = (f'Under the same query attack, the cascade was evaded more often than the expert that it replaces, by up to {ME} percentage points and with the secure policy by up to {MS}; the certificate offers no protection against adaptive attackers.')
EV_LIM = (f'The certificate gives no protection against adaptive attackers, and the cascade makes evasion easier: under the same query attack it was evaded up to {ME} percentage points more often than the expert alone, and up to {MS} points more often with the '
          'secure policy (Section 4.12).')
EV_CON = 'under the same query attack, the cascade is easier to evade than the expert that it replaces, the secure policy does not remove this weakness, and the certificate offers no protection against adaptive attackers.'
