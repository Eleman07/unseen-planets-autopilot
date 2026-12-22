"""Phase 7: the 3D vehicle in realistic worlds, on planets never used before.

Usage: python phase7_high_fidelity.py [dev|final|plot] [worlds per campaign]
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

import plot_style as ps
from monte_carlo import RESULTS, column, load, print_summary, save, wilson
from phase5_thousand_planets import plot_map
from pilots3d import simulate_flight
from world3d import random_world, rotation

DEVELOPMENT, FINAL = 20_000, 9_000_000
NEES_LIMIT = chi2.ppf(0.95, 5)
CALM = dict(lapse=0.0, ripple=(0.0, 3000.0, 0.0), wind=(0.0, 0.0), gust=0.0, terrain=None,
            cda_scale=1.0, thrust_scale=1.0, noise_scale=1.0, imu_bias=(0.0, 0.0, 0.0),
            sensor_faults=False)
# Each entry keeps some of the disturbances of the full world and removes the others
CASES = {
    "none": (), "terrain": ("terrain",), "wind": ("wind", "gust"),
    "model": ("lapse", "ripple", "cda_scale", "thrust_scale"),
    "sensors": ("noise_scale", "imu_bias", "sensor_faults"), "all": tuple(CALM),
}
CASE_NAMES = {"none": "3D body only", "terrain": "+ terrain", "wind": "+ wind, gusts",
              "model": "+ model error", "sensors": "+ sensor faults", "all": "Everything"}


class Named:
    """Just enough of a Campaign for 'print_summary'."""

    def __init__(self, name, pilots):
        self.name, self.pilots = name, dict.fromkeys(pilots)


def fly_world(job):
    seed, g_max, case, pilots = job
    world = random_world(np.random.default_rng([seed, 9]), (1.0, g_max))
    world = replace(world, **{k: v for k, v in CALM.items() if k not in CASES[case]})
    row = {"seed": seed, "planet": {"g": world.g, "rho0": world.rho0, "H": world.H,
                                    "wind": float(np.hypot(*world.wind))}}
    for kind in pilots:
        f = simulate_flight(kind, world, seed)
        end = f.states[-1]
        inside = None if f.nees is None else float(np.mean(f.nees < NEES_LIMIT))
        row[kind] = {
            "success": bool(f.success), "reasons": f.reasons, "fuel": float(f.fuel_left),
            "vh": float(end[5]), "vx": float(np.hypot(end[3], end[4])), "time": float(f.t[-1]),
            "tilt": float(np.degrees(np.arccos(np.clip(rotation(end[6:10])[2, 2], -1, 1)))),
            "slope": float(np.degrees(f.slope)), "warning": f.warning_time,
            "nees": None if f.nees is None else float(np.mean(f.nees)), "nees_inside": inside}
    return row


def campaign(name, first, n, g_max, case, pilots):
    jobs = [(first + i, g_max, case, pilots) for i in range(n)]
    with ProcessPoolExecutor(max(1, min(20, (os.cpu_count() or 2) - 2))) as pool:
        rows = list(pool.map(fly_world, jobs, chunksize=4))
    print_summary(Named(name, pilots), rows)
    return rows


def warning_table(rows):
    ok = column(rows, "adaptive", "success")
    warned = np.array([r["adaptive"]["warning"] is not None for r in rows])
    lead = [r["adaptive"]["time"] - r["adaptive"]["warning"]
            for r in rows if r["adaptive"]["warning"] is not None and not r["adaptive"]["success"]]
    out = {"crashes": int(np.sum(~ok)), "announced": int(np.sum(~ok & warned)),
           "false": int(np.sum(ok & warned)), "landed": int(np.sum(ok)),
           "lead": float(np.median(lead)) if lead else 0.0,
           "false_max_fuel": max([r["adaptive"]["fuel"] for r, a, b in zip(rows, ok, warned)
                                  if a and b], default=0.0)}
    print(f"  warnings: {out['announced']} of {out['crashes']} crashes announced, median "
          f"{out['lead']:.0f} s before contact; {out['false']} false alarms, all with less "
          f"than {out['false_max_fuel']:.0f} kg left")
    return out


def plot_cases(suffix):
    ps.apply()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for j, (pilot, color) in enumerate((("adaptive", ps.BLUE), ("oracle", ps.NEUTRAL))):
        for i, case in enumerate(CASES):
            ok = column(load("phase7_" + case + suffix), pilot, "success")
            low, high = wilson(ok.sum(), len(ok))
            x, rate = i + (j - 0.5) * 0.4, ok.mean()
            ax.errorbar(x, 100 * rate, [[max(0, 100 * (rate - low))], [max(0, 100 * (high - rate))]],
                        color=color, marker="o", ms=6, lw=1.4, capsize=3,
                        label=pilot.capitalize() if i == 0 else None)
            ax.text(x, 100.6, f"{100 * rate:.1f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(len(CASES)), CASE_NAMES.values(), fontsize=8.5)
    ax.set(ylabel="Successful landings, %", ylim=(None, 101.5))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncols=2)
    fig.savefig(RESULTS / f"phase7_cases{suffix}.png")


def plot_example():
    """One complete flight over real terrain, with wind and gusts."""
    ps.apply()
    seed = 21_004
    world = random_world(np.random.default_rng([seed, 9]))
    f = simulate_flight("adaptive", world, seed)
    s, t = f.states, f.t
    ground = world.ground(s[:, 0], s[:, 1])
    tilt = np.degrees(np.arccos(np.clip([rotation(q)[2, 2] for q in s[:, 6:10]], -1, 1)))
    end = t > t[-1] - 25
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.9))
    ax = axes[0, 0]
    along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(s[:, :2], axis=0).T))])
    ax.plot(along, s[:, 2], color=ps.BLUE, label="Vehicle")
    ax.fill_between(along, ground, ground.min() - 300, color="#b9a48c", label="Terrain", lw=0)
    ax.set(xlabel="Distance along the ground, m", ylabel="Elevation, m", title="a) Trajectory")
    ax.legend()
    ax = axes[0, 1]
    ax.plot(t[end], np.hypot(s[end, 3], s[end, 4]), color=ps.ORANGE, label="Horizontal speed")
    ax.plot(t[end], -s[end, 5], color=ps.BLUE, label="Descent rate")
    ax.set(xlabel="Time, s", ylabel="Speed, m/s", title="b) Last 25 seconds")
    ax.legend()
    ax = axes[1, 0]
    ax.plot(t[end], tilt[end], color=ps.BLUE)
    ax.axhline(15, color=ps.MUTED, ls="--", lw=1)
    ax.text(t[-1], 15.6, "limit at contact", ha="right", fontsize=8.5, color=ps.MUTED)
    ax.set(xlabel="Time, s", ylabel="Tilt, deg", ylim=(0, None), title="c) Attitude")
    ax = axes[1, 1]
    wind = np.array([world.wind_at(z - h, (0, 0))[0] for z, h in zip(s[:, 2], ground)])
    n = len(f.estimates)
    ax.plot(t[:n], f.estimates[:, 2], color=ps.BLUE, lw=0.8, label="Estimate")
    ax.plot(t, wind, color=ps.INK, ls="--", lw=1.2, label="True mean wind")
    ax.set(xlabel="Time, s", ylabel="Wind along x, m/s", title="d) Wind with gusts")
    ax.legend()
    fig.savefig(RESULTS / "phase7_flight.png")
    print(f"  example flight: {'landed' if f.success else f.reasons}, g = {world.g:.1f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "dev"
    suffix = "_dev" if mode == "dev" else ""
    first = DEVELOPMENT if mode == "dev" else FINAL
    n = int(sys.argv[2]) if len(sys.argv) > 2 else (60 if mode == "dev" else 1000)
    three = ("rigid", "adaptive", "oracle")
    if mode == "final" and (RESULTS / "phase7_all.json").exists():
        sys.exit("phase7_all.json exists: the final worlds are used only once.")
    if mode != "plot":
        save("phase7_all" + suffix, campaign("Realistic worlds", first, n, 18.0, "all", three))
        save("phase7_stress" + suffix,
             campaign("Realistic worlds, g up to 30", first + 100_000, n, 30.0, "all", three))
        for i, case in enumerate(list(CASES)[:-1]):
            save(f"phase7_{case}{suffix}",
                 campaign(CASE_NAMES[case], first + 200_000 + 10_000 * i, max(n // 2, 20),
                          18.0, case, ("adaptive", "oracle")))
    stress = load("phase7_stress" + suffix)
    summary = {"stress": warning_table(stress), "all": warning_table(load("phase7_all" + suffix))}
    (RESULTS / f"phase7_warnings{suffix}.json").write_text(json.dumps(summary))
    plot_map(stress, f"phase7_stress_map{suffix}.png")
    plot_cases(suffix)
    plot_example()
