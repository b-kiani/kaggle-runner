"""Manuscript figures from the final runs (600 dpi PNG + PDF), Okabe-Ito palette, one colour per method.

usage: python3 analysis/figures.py --root .results/results --agg analysis/out --out paper/figures
"""
import argparse
import glob
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as FS  # noqa: E402
from aggregate import DATASETS, OURS  # noqa: E402
import stats as ST  # noqa: E402

DISPLAY = {OURS: "Ours", OURS + "-secure": "Ours (secure)", "TwoStage-DT-Ens": "Two-stage DT→Ens.",
           "EarlyExit-DNN": "Early-exit DNN", "DecisionTree": "Decision tree", "RandomForest": "Random forest",
           "CatBoost": "CatBoost", "XGBvec": "Expert alone"}


def disp(m, ours_name):
    if m == OURS:
        return ours_name
    if m == OURS + "-secure":
        return ours_name + " (secure)"
    return DISPLAY.get(m, m)


def style(m):
    if m.startswith(OURS):
        return FS.METHOD_STYLE["Ours"]
    return FS.METHOD_STYLE.get(m, ("#555555", "o"))


SUFFIX = ""


def load_ours(root, ds, suffix=None):
    out = []
    sfx = SUFFIX if suffix is None else suffix
    for f in sorted(glob.glob(os.path.join(root, f"c-{ds}{sfx}-s*", "run", "kaggle_output", ds, "seed*", "ours.json"))):
        d = json.load(open(f))
        k = next(iter(d))
        if "error" not in d[k]:
            out.append(d[k])
    return out


# ------------------------------------------------------------------------------------------ Pareto
def pareto(df, out, ours_name, cost="us_per_flow"):
    dss = [d for d in DATASETS if d in df["dataset"].unique()]
    fig, axes = plt.subplots(1, len(dss), figsize=(FS.DOUBLE_COL_IN, 2.35), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        g = df[(df["dataset"] == ds) & df[cost].notna() & df["macro_f1"].notna()]
        agg = g.groupby("method").agg(f1=("macro_f1", "mean"), f1sd=("macro_f1", "std"), c=(cost, "median"),
                                      clo=(cost, "min"), chi=(cost, "max"))
        # non-dominated front (lower cost, higher F1)
        pts = agg.sort_values("c")
        best = -1
        front = []
        for m, r in pts.iterrows():
            if r.f1 > best:
                front.append((r.c, r.f1))
                best = r.f1
        if front:
            fx, fy = zip(*front)
            ax.step(fx, fy, where="post", color="#CCCCCC", lw=0.8, zorder=1)
        texts = []
        for m, r in agg.iterrows():
            col, mk = style(m)
            big = m.startswith(OURS)
            ax.errorbar(r.c, r.f1, yerr=r.f1sd if np.isfinite(r.f1sd) else 0,
                        xerr=[[r.c - r.clo], [r.chi - r.c]], fmt=mk, ms=9 if big else 4.5, color=col,
                        mec="black" if big else col, mew=0.5, elinewidth=0.6, capsize=0, zorder=5 if big else 3)
            texts.append(ax.text(r.c, r.f1, disp(m, ours_name), fontsize=5.5, fontweight="bold" if big else "normal",
                                 color="black" if big else "#333333", zorder=6))
        ax.set_xscale("log")
        lo, hi = agg.f1.min(), agg.f1.max()
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.12 * (hi - lo))
        ax.set_xlim(agg.c.min() / 2.5, agg.c.max() * 6)
        try:
            from adjustText import adjust_text
            adjust_text(texts, x=list(agg.c), y=list(agg.f1), ax=ax, expand=(1.4, 2.0), force_text=(0.6, 1.0), force_static=(0.8, 1.2),
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.4))
        except ImportError:
            pass
        ax.set_title(DATASETS[ds])
        ax.set_xlabel("CPU cost (µs/flow, 1 thread, log)")
        ax.grid(True, which="major", lw=0.3, alpha=0.5)
    axes[0][0].set_ylabel("Macro-F1")
    fig.tight_layout()
    FS.save(fig, os.path.join(out, f"fig_pareto_{cost}.png"))


# ------------------------------------------------------------------------------- guarantee validation
def validation(root, out):
    dss = [d for d in DATASETS if load_ours(root, d)]
    fig, axes = plt.subplots(1, len(dss), figsize=(FS.DOUBLE_COL_IN, 2.2), squeeze=False)
    for ax, ds in zip(axes[0], dss):
        runs = load_ours(root, ds)
        eps = runs[0]["budgets"]["eps_cons"]
        cert = np.concatenate([np.asarray(r["validation"][max(r["validation"], key=int)]["cons_values"]) for r in runs])
        plug = np.concatenate([np.asarray(r["validation_plugin"]["cons_values"]) for r in runs])
        bins = np.linspace(0, max(cert.max(), plug.max(), eps) * 1.05, 40)
        ax.hist(plug, bins=bins, color=FS.OKABE_ITO["grey"], alpha=0.7, label=f"plug-in ({np.mean(plug > eps):.0%} > ε)")
        ax.hist(cert, bins=bins, color=FS.OKABE_ITO["vermillion"], alpha=0.8, label=f"certified ({np.mean(cert > eps):.1%} > ε)")
        ax.axvline(eps, color="black", lw=0.8, ls="--")
        ax.set_title(DATASETS[ds])
        ax.set_xlabel("realised disagreement with expert")
        ax.legend(frameon=False, fontsize=6)
    axes[0][0].set_ylabel("re-splits")
    fig.tight_layout()
    FS.save(fig, os.path.join(out, "fig_validation.png"))


# ------------------------------------------------------------------------------------- sweeps
def sweeps(root, out):
    dss = [d for d in DATASETS if load_ours(root, d)]
    fig, axes = plt.subplots(1, 2, figsize=(FS.DOUBLE_COL_IN, 2.3))
    for ds in dss:
        runs = load_ours(root, ds)
        col = {"ciciot2023": FS.OKABE_ITO["blue"], "ciciomt2024": FS.OKABE_ITO["green"],
               "ciciiot2025": FS.OKABE_ITO["orange"]}[ds]
        eps_keys = sorted({k for r in runs for k in r.get("sweeps", {}) if k.startswith("cons_")},
                          key=lambda k: float(k.split("_")[1]))
        base_eps = runs[0]["budgets"]["eps_cons"]
        xs, ys, sd = [], [], []
        for k in eps_keys + ["base"]:
            vals = [r["variants"]["certified"]["exit_rate"] if k == "base" else r["sweeps"][k]["exit_rate"] for r in runs]
            xs.append(base_eps if k == "base" else float(k.split("_")[1]))
            ys.append(np.mean(vals))
            sd.append(np.std(vals))
        o = np.argsort(xs)
        axes[0].errorbar(np.array(xs)[o], np.array(ys)[o], yerr=np.array(sd)[o], marker="o", ms=3, color=col,
                         label=DATASETS[ds], capsize=1.5, lw=1)
        ns = sorted({int(n) for r in runs for n in r.get("calibration_size", {})})
        if ns:
            m = [np.mean([r["calibration_size"][str(n)]["exit_rate"] for r in runs]) for n in ns]
            axes[1].plot(ns, m, marker="o", ms=3, color=col, label=DATASETS[ds])
    axes[0].set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, NullFormatter
    tick_eps = sorted({float(k.split("_")[1]) for d in dss for r in load_ours(root, d) for k in r.get("sweeps", {})
                       if k.startswith("cons_")} | {base_eps})
    axes[0].xaxis.set_major_locator(FixedLocator(tick_eps))
    axes[0].xaxis.set_minor_locator(NullLocator())
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_xticklabels([f"{t:g}" for t in tick_eps])
    axes[0].set_xlabel("tolerance ε (disagreement and per-class recall loss)")
    axes[0].set_ylabel("fast-path share of flows")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("calibration flows n")
    axes[1].set_ylabel("fast-path share of flows")
    axes[0].legend(frameon=False)
    for ax in axes:
        ax.grid(True, lw=0.3, alpha=0.5)
    fig.tight_layout()
    FS.save(fig, os.path.join(out, "fig_sweeps.png"))


# ------------------------------------------------------------------------------ per-class recall
def per_class(root, out, ours_name):
    """Realised per-class recall loss of the certified fast path (relative to the reference expert, test split)
    against that class's certified budget eps_k = max(eps_recall, 2 eps_min(n_k)), one point per class and seed."""
    dss = [d for d in DATASETS if load_ours(root, d)]
    cols = {"ciciot2023": FS.OKABE_ITO["blue"], "ciciomt2024": FS.OKABE_ITO["green"], "ciciiot2025": FS.OKABE_ITO["orange"]}
    mks = {"ciciot2023": "o", "ciciomt2024": "s", "ciciiot2025": "^"}
    fig, ax = plt.subplots(figsize=(FS.SINGLE_COL_IN if hasattr(FS, "SINGLE_COL_IN") else 3.4, 2.5))
    allx = []
    for ds in dss:
        xs, ys = [], []
        for r in load_ours(root, ds):
            v = r["variants"]["certified_refslow"]
            e, c, b = r["expert_report"]["per_class"], v["report"]["per_class"], v["budgets"]
            for i, k in enumerate(e):
                eps = b.get(f"recall_{i}")
                if eps is None or k not in c:
                    continue
                xs.append(eps)
                ys.append(e[k]["recall"] - c[k]["recall"])
        allx += xs
        ax.scatter(xs, ys, s=7, marker=mks[ds], color=cols[ds], alpha=0.7, edgecolor="none",
                   label=f"{DATASETS[ds]} ({sum(np.array(ys) > np.array(xs))}/{len(xs)} above)")
    xx = np.logspace(np.log10(min(allx) * 0.8), 0, 50)
    ax.plot(xx, xx, color="black", lw=0.8, ls="--", label="budget (loss = ε$_k$)")
    ax.axhline(0, color="#888888", lw=0.4)
    ax.set_xscale("log")
    ax.set_xlim(min(allx) * 0.8, 1.05)
    ax.set_ylim(-0.08, 0.2)
    ax.set_xlabel("certified per-class budget ε$_k$")
    ax.set_ylabel("realised recall loss (test)")
    ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    ax.grid(True, lw=0.3, alpha=0.5)
    fig.tight_layout()
    FS.save(fig, os.path.join(out, "fig_per_class.png"))


# ------------------------------------------------------------------------------------- CD diagram
def cd_diagram(avg_rank, cd, out, name, ours_name, lower_better_label="better"):
    """Demsar-style critical-difference diagram; groups of methods whose average ranks differ by less than CD
    are joined by thick bars drawn between the axis and the labels."""
    items = sorted(avg_rank.items(), key=lambda t: t[1])
    k = len(items)
    rs = [r for _, r in items]
    cl = []
    for i in range(k):
        j = max(jj for jj in range(i, k) if rs[jj] - rs[i] < cd)
        if j > i and not any(a <= i and b >= j for a, b in cl):
            cl.append((i, j))
    half = (k + 1) // 2
    y0 = 0.0
    bar0, bar_step = -0.35, -0.22
    lab0 = bar0 + bar_step * len(cl) - 0.25
    lab_step = -0.42
    bottom = lab0 + lab_step * (half - 1) - 0.4
    top = 1.15
    fig, ax = plt.subplots(figsize=(FS.DOUBLE_COL_IN, 0.42 * (top - bottom)))
    lo, hi = 1, k
    ax.set_xlim(lo - 3.2, hi + 3.2)
    ax.set_ylim(bottom, top)
    ax.axis("off")
    ax.plot([lo, hi], [y0, y0], color="black", lw=0.8)
    for t in range(lo, hi + 1):
        ax.plot([t, t], [y0, y0 + 0.12], color="black", lw=0.8)
        ax.text(t, y0 + 0.2, str(t), ha="center", va="bottom", fontsize=6.5)
    ax.plot([lo, lo + cd], [y0 + 0.75, y0 + 0.75], color="black", lw=1.2)
    for xx in (lo, lo + cd):
        ax.plot([xx, xx], [y0 + 0.68, y0 + 0.82], color="black", lw=1.0)
    ax.text(lo + cd / 2, y0 + 0.85, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=6.5)
    for i, (m, r) in enumerate(items):
        left = i < half
        yy = lab0 + (i if left else (k - 1 - i)) * lab_step
        xx = lo - 0.4 if left else hi + 0.4
        ax.plot([r, r, xx], [y0, yy, yy], color="black", lw=0.6)
        bold = m.startswith(OURS)
        ax.text(xx + (-0.08 if left else 0.08), yy, f"{disp(m, ours_name)} ({r:.2f})", ha="right" if left else "left",
                va="center", fontsize=6.5, fontweight="bold" if bold else "normal")
    for n, (a, b) in enumerate(cl):
        yy = bar0 + bar_step * n
        ax.plot([rs[a] - 0.05, rs[b] + 0.05], [yy, yy], color="black", lw=2.2, solid_capstyle="round", zorder=4)
    FS.save(fig, os.path.join(out, f"fig_cd_{name}.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".results/results")
    ap.add_argument("--agg", default="analysis/out")
    ap.add_argument("--out", default="paper/figures")
    ap.add_argument("--ours-name", default="Ours")
    ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    global SUFFIX
    SUFFIX = a.suffix
    FS.apply()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(os.path.join(a.agg, "rows.csv"))
    # competitors only: the secure policy, the reference-slow-path variant and the reference expert alone are
    # analysed separately (they are not deployed alternatives)
    main_df = df[~df["method"].isin([OURS + "-secure", OURS + "-refslow", "XGBvec"])]
    pareto(main_df, a.out, a.ours_name)
    if "us_per_flow_natural" in df:
        pareto(main_df, a.out, a.ours_name, cost="us_per_flow_natural")
    validation(a.root, a.out)
    sweeps(a.root, a.out)
    per_class(a.root, a.out, a.ours_name)
    methods = [m for m in main_df["method"].unique() if m != "TabPFN-v2"]
    for metric, hib, name in (("macro_f1", True, "f1"), ("us_per_flow", False, "cost")):
        M = ST.matrix(main_df, metric, methods)
        if len(M) >= 2:
            r = ST.friedman_nemenyi(M, higher_is_better=hib)
            cd_diagram(r["avg_rank"], r["cd_0.05"], a.out, name, a.ours_name)
            with open(os.path.join(a.out, f"stats_{name}.json"), "w") as f:
                json.dump({**r, "wilcoxon_vs_ours": ST.wilcoxon_vs(M, OURS, higher_is_better=hib)}, f, indent=2)
    print("figures in", a.out)


if __name__ == "__main__":
    main()
