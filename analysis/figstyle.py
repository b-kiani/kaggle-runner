"""Shared figure style for the manuscript (MDPI: >= 600 dpi, RGB, readable at print size).

Colour-blind-safe Okabe-Ito palette; one fixed colour per method across all figures; sans-serif
text at 8-9 pt for a single-column width of ~8.5 cm or a full width of ~17 cm.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

OKABE_ITO = {
    "black": "#000000", "orange": "#E69F00", "skyblue": "#56B4E9", "green": "#009E73",
    "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
    "grey": "#999999",
}

# fixed colour + marker per method (ours always vermillion, drawn last and largest)
METHOD_STYLE = {
    "Ours": (OKABE_ITO["vermillion"], "*"),
    "TabPFN-v2": (OKABE_ITO["purple"], "P"),
    "TabM": (OKABE_ITO["blue"], "D"),
    "RealMLP": (OKABE_ITO["skyblue"], "v"),
    "EarlyExit-DNN": (OKABE_ITO["green"], "^"),
    "TwoStage-DT-Ens": (OKABE_ITO["orange"], "s"),
    "XGBoost": ("#4D4D4D", "o"),
    "XGBvec": (OKABE_ITO["vermillion"], "o"),
    "CatBoost": ("#666666", "o"),
    "LightGBM": ("#7F7F7F", "o"),
    "RandomForest": ("#A6A6A6", "o"),
    "DecisionTree": ("#BFBFBF", "o"),
    "MLP": ("#8C8C8C", "x"),
}

SINGLE_COL_IN = 3.35   # ~8.5 cm
DOUBLE_COL_IN = 6.7    # ~17 cm


def apply():
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.2,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
        "pdf.fonttype": 42,
    })


def save(fig, path):
    fig.savefig(path, dpi=600)
    plt.close(fig)
