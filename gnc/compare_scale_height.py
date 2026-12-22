"""Why the filter estimates 1/H and not ln(H), as first planned.

Both filters are identical except for the seventh state. They watch the same
oracle landings, on development planets, with the same sensor noise.
"""
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ekf import PlanetEKF
from monte_carlo import DEVELOPMENT_SEEDS, NEES_LIMIT, RESULTS
from pilots import DT
from phase2_landing import oracle_landing
from planet_generator import random_planet
from sensors import SensorNoise, read_sensors
from vehicle import Vehicle


class LogScaleHeightEKF(PlanetEKF):
    """Same filter, with ln(H) as the seventh state."""

    def start(self, reading):
        super().start(reading)
        inv_H = self.x[6]
        self.x[6] = np.log(1000.0 / inv_H)
        self.P[6, :] *= -1.0 / inv_H      # d ln(H) / d(1000/H) = -H/1000
        self.P[:, 6] *= -1.0 / inv_H

    def drag_acc(self, x, m):
        y = x.copy()
        y[6] = 1000.0 / np.exp(x[6])
        acc, J = super().drag_acc(y, m)
        J[:, 6] *= -y[6]
        return acc, J


def watch(seed):
    planet = random_planet(np.random.default_rng(seed))
    _, states, thrusts = oracle_landing(planet, Vehicle())
    out = []
    for kind, last in ((PlanetEKF, 1000.0 / planet.H), (LogScaleHeightEKF, np.log(planet.H))):
        rng = np.random.default_rng(seed + 1_000_000_000)
        noise, nees = SensorNoise(), []
        ekf = kind(read_sensors(states[0], np.zeros(2), planet, Vehicle(), noise, rng),
                   Vehicle(), noise)
        for state, thrust in zip(states[1:-1], thrusts[:-1]):
            ekf.predict(thrust, DT)
            ekf.update(read_sensors(state, thrust, planet, Vehicle(), noise, rng), thrust)
            e = ekf.x[1:7] - np.array([*state[1:4], planet.g, np.log(planet.rho0), last])
            nees.append(e @ np.linalg.solve(ekf.P[1:7, 1:7], e))
        out.append((np.mean(nees), np.mean(np.array(nees) < NEES_LIMIT)))
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        r = np.array(list(pool.map(watch, range(DEVELOPMENT_SEEDS, DEVELOPMENT_SEEDS + 100))))
    summary = {}
    for i, name in enumerate(("1/H", "ln(H)")):
        summary[name] = {"median": float(np.median(r[:, i, 0])),
                         "mean": float(np.mean(r[:, i, 0])), "inside": float(np.mean(r[:, i, 1]))}
        print(f"{name:6s} NEES per flight: median = {summary[name]['median']:.2f}, "
              f"mean = {summary[name]['mean']:.4g}, "
              f"inside 95% limit = {100 * summary[name]['inside']:.1f}%")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scale_height_comparison.json").write_text(json.dumps(summary))
