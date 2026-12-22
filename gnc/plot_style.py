"""Shared look for every figure."""
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GOOD, BAD, NEUTRAL = "#0aac23", "#dc3c3d", "#8a8a8a"
INK, MUTED = "#191919", "#666666"


def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 10,
        "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK, "axes.titlesize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.6,
        "savefig.dpi": 220, "figure.constrained_layout.use": True,
    })
