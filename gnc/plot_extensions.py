"""Figure for phase 6: landing rate of each filter, from the saved final results."""
import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps
from monte_carlo import RESULTS, column, load, wilson

if __name__ == "__main__":
    ps.apply()
    cases = [("phase6_bias", "IMU bias"), ("phase6_wind", "Wind"), ("phase6_both", "Bias and wind")]
    pilots = [("basic filter", ps.ORANGE), ("extended filter", ps.BLUE), ("oracle", ps.NEUTRAL)]
    fig, ax = plt.subplots(figsize=(5.6, 2.7))
    for j, (label, color) in enumerate(pilots):
        for i, (key, _) in enumerate(cases):
            ok = column(load(key), label, "success")
            low, high = wilson(ok.sum(), len(ok))
            x = i + (j - 1) * 0.27
            ax.bar(x, 100 * ok.mean(), 0.25, color=color,
                   label=label.capitalize() if i == 0 else None)
            ax.errorbar(x, 100 * ok.mean(), [[100 * (ok.mean() - low)], [100 * (high - ok.mean())]],
                        color=ps.INK, lw=0.9, capsize=2)
            ax.text(x, 100 * high + 1.5, f"{100 * ok.mean():.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3), [c[1] for c in cases])
    ax.set(ylabel="Successful landings, %", ylim=(0, 112), yticks=np.arange(0, 101, 25))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=3)
    fig.savefig(RESULTS / "phase6_extensions.png")
