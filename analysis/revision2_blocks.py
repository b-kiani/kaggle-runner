"""Revision 2: CIC IIoT 2025 re-splits by whole scenarios (a scenario's windows all go to calibration or all to evaluation)."""
import json
import sys

import numpy as np

sys.path.insert(0, "analysis")
from r2lib import EPS_COND, certa2, load, realised  # noqa: E402

R, rows, per = 200, [], []
for s in range(5):
    d = load("ciciiot2025", s)
    pool = tuple(np.concatenate([d[f"{q}_cal_b"], d[f"{q}_test"]]) for q in ("leaf", "ref", "y"))
    scen = np.concatenate([d["scen_cal_b"], d["scen_test"]])
    u, inv, cnt = np.unique(scen, return_inverse=True, return_counts=True)
    # scenario -> class (every scenario carries one label), split half of the scenarios of every class
    cl = np.array([np.bincount(pool[2][inv == i]).argmax() for i in range(len(u))])
    per.append({"scenarios": len(u), "median_windows": float(np.median(cnt)), "classes_with_one_scenario": int((np.bincount(cl) == 1).sum())})
    rng = np.random.default_rng([s, 1])
    for rep in range(R):
        g = np.zeros(len(u), dtype=bool)
        for k in np.unique(cl):
            i = rng.permutation(np.flatnonzero(cl == k))
            g[i[: len(i) // 2 + (len(i) % 2) * int(rng.random() < 0.5)]] = True
        c = g[inv]
        r = certa2(d, s * 1000 + rep, pool=tuple(q[c] for q in pool))
        x = realised(r.exit_mask_, d["leaf_class"], *(q[~c] for q in pool), r.class_eps_)
        rows.append([x["share"], x["miss"] > .001, x["cons"] > .01, x["excess"] > 0, x["cons"]])
a = np.array(rows, float)
o = {"R": R, "per_seed": per, "share": a[:, 0].mean(), "v_miss": a[:, 1].mean(), "v_cons": a[:, 2].mean(), "v_rec": a[:, 3].mean(),
     "v_any": (a[:, 1:4].max(1)).mean(), "cons": a[:, 4].mean(), "cons_p95": np.percentile(a[:, 4], 95)}
json.dump(o, open("analysis/revision2/blocks_scenario.json", "w"), indent=1, default=float)
print(o)
