"""Monte Carlo campaigns: many random planets, several pilots on each one."""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from ekf import G_RANGE
from pilots import simulate_landing
from planet_generator import random_planet
from vehicle import Vehicle

RESULTS = Path(__file__).resolve().parent.parent / "results"

# Two separate groups of planets. The second one is for the final result only.
DEVELOPMENT_SEEDS = 1_000
FINAL_SEEDS = 5_000_000
NEES_LIMIT = chi2.ppf(0.95, 6)


@dataclass
class Campaign:
    """'pilots' maps a label to (kind, EKF options)."""
    name: str
    pilots: dict
    g_range: tuple = G_RANGE
    max_wind: float = 0.0
    bias_sigma: float = 0.0


def fly_planet(args):
    campaign, seed = args
    rng = np.random.default_rng(seed)
    planet = random_planet(rng, campaign.g_range, campaign.max_wind)
    bias = campaign.bias_sigma * rng.standard_normal(2)
    row = {"seed": seed, "planet": asdict(planet), "bias": bias.tolist()}
    for label, (kind, options) in campaign.pilots.items():
        f = simulate_landing(kind, planet, Vehicle(), seed + 1_000_000_000,
                             imu_bias=bias, **options)
        row[label] = {
            "success": f.success, "fuel": float(f.fuel_left),
            "vx": float(f.states[-1, 2]), "vh": float(f.states[-1, 3]),
            "time": float(f.t[-1]), "warned": bool(f.warned),
            "nees": None if f.nees is None else float(np.mean(f.nees)),
            "nees_inside": None if f.nees is None else float(np.mean(f.nees < NEES_LIMIT)),
            "g_error": None if f.nees is None else float(f.estimates[-1, 4] - planet.g),
        }
    return row


def run_campaign(campaign, first_seed, n):
    workers = max(1, min(20, (os.cpu_count() or 2) - 2))
    jobs = [(campaign, first_seed + i) for i in range(n)]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(fly_planet, jobs, chunksize=5))


def column(rows, label, key):
    return np.array([r[label][key] for r in rows])


def wilson(successes, n, z=1.96):
    """95% confidence interval for a success rate; also valid near 0 and 1."""
    p = successes / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap(values, statistic=np.median, n=2000):
    rng = np.random.default_rng(0)
    values = np.asarray(values)
    samples = [statistic(rng.choice(values, len(values))) for _ in range(n)]
    return np.percentile(samples, [2.5, 97.5])


def print_summary(campaign, rows):
    print(f"\n{campaign.name}: {len(rows)} planets")
    for label in campaign.pilots:
        ok = column(rows, label, "success")
        low, high = wilson(ok.sum(), len(ok))
        nees = rows[0][label]["nees"]
        text = "" if nees is None else (
            f"  NEES median = {np.median(column(rows, label, 'nees')):.2f}, inside 95% limit = "
            f"{100 * np.mean(column(rows, label, 'nees_inside')):.1f}%")
        print(f"  {label:22s} {ok.sum():5d} landed = {100 * ok.mean():5.1f}% "
              f"[{100 * low:.1f}, {100 * high:.1f}]  max |vh| = "
              f"{np.abs(column(rows, label, 'vh')).max():6.2f} m/s{text}")


def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))
