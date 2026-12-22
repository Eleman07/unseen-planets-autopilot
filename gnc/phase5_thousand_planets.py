"""Phase 5: three pilots on the same 1,000 unseen planets.

Usage: python phase5_thousand_planets.py [dev|final|plot] [number of planets]
The final planets are meant to be used once, so existing results are not redone.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps
from monte_carlo import (DEVELOPMENT_SEEDS, FINAL_SEEDS, RESULTS, Campaign, bootstrap,
                         column, load, print_summary, run_campaign, save)

PILOTS = {"rigid": ("rigid", {}), "adaptive": ("adaptive", {}), "oracle": ("oracle", {})}
NOMINAL = Campaign("Nominal planets", PILOTS)
# Beyond the design range: many of these planets are impossible for this vehicle
STRESS = Campaign("Stress planets, g up to 30 m/s^2", PILOTS, g_range=(1.0, 30.0))


def compare(rows):
    a, b, c = (column(rows, k, "success") for k in ("rigid", "adaptive", "oracle"))
    print(f"  adaptive / oracle successes: {b.sum()} / {c.sum()} = {b.sum() / c.sum():.4f}")
    print(f"  oracle lands but adaptive does not: {np.sum(c & ~b)}, "
          f"the opposite: {np.sum(b & ~c)}")
    print(f"  adaptive lands but rigid does not: {np.sum(b & ~a)}, "
          f"the opposite: {np.sum(a & ~b)}")
    warned = column(rows, "adaptive", "warned")
    print(f"  adaptive warnings: {np.sum(warned & ~b)} of {np.sum(~b)} crashes were announced, "
          f"{np.sum(warned & b)} false alarms")
    both = b & c
    extra = (column(rows, "oracle", "fuel") - column(rows, "adaptive", "fuel"))[both]
    low, high = bootstrap(extra)
    print(f"  cost of not knowing: median {np.median(extra):.1f} kg [{low:.1f}, {high:.1f}], "
          f"5th-95th percentile {np.percentile(extra, 5):.1f} to "
          f"{np.percentile(extra, 95):.1f} kg")


def plot_map(rows, filename):
    """One dot per planet: landed, crashed, or impossible even for the oracle."""
    ps.apply()
    g = np.array([r["planet"]["g"] for r in rows])
    rho = np.array([r["planet"]["rho0"] for r in rows])
    possible = column(rows, "oracle", "success")
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.4), sharey=True)
    for ax, label, title in zip(axes, ("rigid", "adaptive"),
                                ("a) Rigid pilot", "b) Adaptive pilot")):
        ok = column(rows, label, "success")
        for mask, color, marker, text in (
                (ok, ps.GOOD, "o", "Landed"),
                (~ok & possible, ps.BAD, "X", "Crashed"),
                (~ok & ~possible, ps.NEUTRAL, "s", "Oracle fails too")):
            if mask.any():
                ax.scatter(g[mask], rho[mask], s=13, c=color, marker=marker,
                           edgecolors="white", linewidths=0.3,
                           label=f"{text} ({mask.sum()})")
        ax.set(yscale="log", xlabel=r"Gravity, m/s$^2$", title=title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncols=3,
                  fontsize=8, handletextpad=0.1, columnspacing=0.8)
    axes[0].set_ylabel(r"Surface density, kg/m$^3$")
    fig.savefig(RESULTS / filename)


def plot_fuel(rows, filename):
    ps.apply()
    both = column(rows, "adaptive", "success") & column(rows, "oracle", "success")
    extra = (column(rows, "oracle", "fuel") - column(rows, "adaptive", "fuel"))[both]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.hist(extra, bins=40, color=ps.BLUE, edgecolor="white", linewidth=0.4)
    ax.axvline(np.median(extra), color=ps.INK, ls="--", lw=1)
    ax.text(np.median(extra), ax.get_ylim()[1], f"  median {np.median(extra):.1f} kg",
            va="top", fontsize=9)
    ax.set(xlabel="Extra fuel used by the adaptive pilot, kg", ylabel="Planets")
    fig.savefig(RESULTS / filename)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else (100 if mode == "dev" else 1000)
    suffix = "_dev" if mode == "dev" else ""
    first = DEVELOPMENT_SEEDS if mode == "dev" else FINAL_SEEDS
    for key, campaign, offset in (("phase5_nominal", NOMINAL, 0),
                                  ("phase5_stress", STRESS, 100_000)):
        if mode == "final" and (RESULTS / f"{key}.json").exists():
            sys.exit(f"{key}.json exists: the final planets are used only once.")
        if mode == "plot":
            rows = load(key)
        else:
            rows = run_campaign(campaign, first + offset, n)
            save(key + suffix, rows)
        print_summary(campaign, rows)
        compare(rows)
        plot_map(rows, f"{key}{suffix}_map.png")
        plot_fuel(rows, f"{key}{suffix}_fuel.png")
