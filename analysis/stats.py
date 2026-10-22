"""Statistical comparison over blocks (dataset x seed): Friedman test, Nemenyi critical difference,
and paired Wilcoxon signed-rank tests of one method against every other with Holm correction.
(Demsar, JMLR 2006; Benavoli et al., JMLR 2016 recommend reporting effect sizes alongside.)"""
import numpy as np
import pandas as pd
from scipy import stats

# Studentized range statistic / sqrt(2) for alpha = 0.05, k = 2..20 (Demsar 2006, Table 5 extended)
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
       11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489,
       19: 3.517, 20: 3.544}


def matrix(df, metric, methods):
    """blocks x methods matrix of a metric (only blocks where every method has a value)."""
    p = df[df["method"].isin(methods)].pivot_table(index=["dataset", "seed"], columns="method", values=metric)
    return p[methods].dropna()


def friedman_nemenyi(M, higher_is_better=True):
    X = M.to_numpy()
    n, k = X.shape
    R = pd.DataFrame(X if not higher_is_better else -X, index=M.index, columns=M.columns).rank(axis=1, method="average")
    avg = R.mean(0)
    chi2, p = stats.friedmanchisquare(*[X[:, j] for j in range(k)])
    # Iman-Davenport correction
    ff = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) != chi2 else np.inf
    p_ff = 1 - stats.f.cdf(ff, k - 1, (k - 1) * (n - 1))
    cd = Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6.0 * n))
    return {"n_blocks": n, "k": k, "avg_rank": avg.sort_values().to_dict(), "friedman_chi2": float(chi2),
            "friedman_p": float(p), "iman_davenport_F": float(ff), "iman_davenport_p": float(p_ff), "cd_0.05": float(cd)}


def holm(pvals):
    items = sorted(pvals.items(), key=lambda t: t[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        out[k] = running
    return out


def wilcoxon_vs(M, ref, higher_is_better=True):
    res, raw = {}, {}
    for m in M.columns:
        if m == ref:
            continue
        d = (M[ref] - M[m]).to_numpy()
        if not higher_is_better:
            d = -d
        if np.allclose(d, 0):
            raw[m] = 1.0
            res[m] = {"median_diff": 0.0, "wins": 0, "losses": 0, "ties": int(len(d))}
            continue
        w = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
        raw[m] = float(w.pvalue)
        res[m] = {"median_diff": float(np.median(d)), "mean_diff": float(np.mean(d)), "wins": int((d > 0).sum()),
                  "losses": int((d < 0).sum()), "ties": int((d == 0).sum()), "p": float(w.pvalue)}
    adj = holm(raw)
    for m in res:
        res[m]["p_holm"] = float(adj[m])
    return res
