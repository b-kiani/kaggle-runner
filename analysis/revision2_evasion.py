"""Revision 2, Table 16: the same query attack on every model (per-flow outcomes of r3e-<ds>)."""
import glob
import json

import numpy as np

ROOT = ".results/results"
DS = ("ciciot2023", "ciciomt2024", "ciciiot2025")
TAUS = (0.05, 0.1, 0.25, 0.5, 2.0)
MODELS = {"decision_tree": ["proj", "query"], "xgboost": ["proj", "query"], "expert": ["proj", "query"],
          "certa_efficient": ["proj", "query", "query_expert"], "certa_secure": ["proj", "query", "query_expert"]}


def flows(ds):
    out = {}
    for f in glob.glob(f"{ROOT}/r3e-{ds}*/run/kaggle_output/{ds}/seed*/evasion3_flows.npz"):
        s = int(f.split("/seed")[-1].split("/")[0])
        z = np.load(f)
        out[s] = {k: z[k] for k in z.files}
    return out


def hit(z, setting, m, atk, t):
    if atk == "proj":
        return z[f"{setting}|{m}|proj"] <= t
    k = f"{setting}|{m}|{atk}|{t}"
    return z[k] if k in z else None


def main():
    R = {}
    for ds in DS:
        F = flows(ds)
        if not F:
            continue
        R[ds] = {"seeds": sorted(F), "n_flows": int(sum(len(z["att"]) for z in F.values())), "rates": {}, "paired": {}}
        for st in ("free", "realisable"):
            for t in TAUS:
                per = {}
                for m, atks in MODELS.items():
                    hs = {a: [hit(F[s], st, m, a, t) for s in sorted(F)] for a in atks}
                    if any(h is None for v in hs.values() for h in v):
                        hs = {a: v for a, v in hs.items() if all(h is not None for h in v)}
                    if not hs:
                        continue
                    hs["strongest"] = [np.logical_or.reduce([hs[a][i] for a in hs]) for i in range(len(F))] if len(hs) == len(atks) else None
                    for a, v in hs.items():
                        if v is None:
                            continue
                        r = [float(h.mean()) for h in v]
                        R[ds]["rates"][f"{st}|{m}|{a}|{t}"] = {"mean": float(np.mean(r)), "sd": float(np.std(r, ddof=1)) if len(r) > 1 else 0.0,
                                                              "min": min(r), "max": max(r), "seeds": r}
                        per[(m, a)] = v
                for m in ("certa_efficient", "certa_secure"):
                    for a in ("query", "strongest"):
                        if (m, a) in per and ("expert", a) in per:
                            d = [float(x.mean() - y.mean()) for x, y in zip(per[(m, a)], per[("expert", a)])]
                            R[ds]["paired"][f"{st}|{m}|{a}|{t}"] = {"diff": float(np.mean(d)), "sd": float(np.std(d, ddof=1)) if len(d) > 1 else 0.0,
                                                                   "min": min(d), "max": max(d)}
    json.dump(R, open("analysis/revision2/evasion.json", "w"), indent=1)
    for ds, r in R.items():
        print("==", ds, "seeds", r["seeds"], "flows", r["n_flows"])
        for st in ("free", "realisable"):
            for m, atks in MODELS.items():
                for a in atks + ["strongest"]:
                    v = [r["rates"].get(f"{st}|{m}|{a}|{t}") for t in TAUS]
                    print(f"  {st:10s} {m:16s} {a:13s}", " ".join("   -  " if x is None else f"{100 * x['mean']:6.1f}" for x in v))
        for k, v in r["paired"].items():
            print("   paired", k, f"{100 * v['diff']:+.1f} ± {100 * v['sd']:.1f}")


if __name__ == "__main__":
    main()
