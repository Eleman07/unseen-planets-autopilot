"""Phase 3: the EKF watches an oracle landing and learns the planet."""
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

from ekf import PlanetEKF
from phase2_landing import DT, EARTH, oracle_landing
from planet_generator import random_planet
from sensors import SensorNoise, read_sensors
from vehicle import Vehicle

VEHICLE = Vehicle()
NOISE = SensorNoise()
N_PLANETS = 100
PROGRESS = np.linspace(0.0, 1.0, 21)   # fraction of the flight


def watch_flight(planet, seed):
    """Replay an oracle flight through the sensors and the filter."""
    rng = np.random.default_rng(seed)
    times, states, thrusts = oracle_landing(planet, VEHICLE)
    first = read_sensors(states[0], np.zeros(2), planet, VEHICLE, NOISE, rng)
    ekf = PlanetEKF(first, VEHICLE, NOISE)
    log_t, log_x, log_sigma, log_nees = [], [], [], []
    # Skip the last state: the contact step is shorter than DT
    for k in range(1, len(states) - 1):
        thrust = thrusts[k - 1]
        ekf.predict(thrust, DT)
        ekf.update(read_sensors(states[k], thrust, planet, VEHICLE, NOISE, rng), thrust)

        truth = np.array([*states[k, :4], planet.g, np.log(planet.rho0),
                          1000.0 / planet.H])
        # x is left out: no sensor measures it and the guidance ignores it
        e = (ekf.x[:7] - truth)[1:]
        log_t.append(times[k])
        log_x.append(ekf.x)
        log_sigma.append(np.sqrt(np.diag(ekf.P)))
        log_nees.append(e @ np.linalg.solve(ekf.P[1:7, 1:7], e))
    return tuple(np.array(a) for a in (log_t, log_x, log_sigma, log_nees))


def check_jacobian():
    rng = np.random.default_rng(0)
    first = read_sensors(np.array([0.0, 10_000.0, 50.0, -200.0, 10_000.0]),
                         np.zeros(2), EARTH, VEHICLE, NOISE, rng)
    ekf = PlanetEKF(first, VEHICLE, NOISE)
    _, J = ekf.drag_acc(ekf.x, ekf.m)
    numeric = np.zeros((2, len(ekf.x)))
    for i in range(len(ekf.x)):
        d = np.zeros(len(ekf.x))
        d[i] = 1e-5 * max(1.0, abs(ekf.x[i]))
        numeric[:, i] = (ekf.drag_acc(ekf.x + d, ekf.m)[0]
                         - ekf.drag_acc(ekf.x - d, ekf.m)[0]) / (2 * d[i])
    err = np.max(np.abs(J - numeric))
    print(f"[1] Jacobian vs finite differences: max error = {err:.1e}")
    assert err < 1e-6


def test_one_planet(seed):
    """Return NEES during the flight, final g error and time to learn g."""
    planet = random_planet(np.random.default_rng(seed))
    t, x, sigma, nees = watch_flight(planet, seed + 1_000_000)
    index = np.round(PROGRESS * (len(t) - 1)).astype(int)
    learned = t[np.argmax(sigma[:, 4] < 0.1)]
    return nees[index], abs(x[-1, 4] - planet.g), learned


def check_many_planets():
    with ProcessPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(test_one_planet, range(N_PLANETS)))
    nees = np.array([r[0] for r in results])
    g_error = np.array([r[1] for r in results])
    learned = np.array([r[2] for r in results])
    inside = np.mean(nees < chi2.ppf(0.95, 6))
    print(f"[2] {N_PLANETS} random planets:")
    print(f"    g error at landing: max = {g_error.max():.4f} m/s^2")
    print(f"    time to know g within 0.1 m/s^2 (1 sigma): "
          f"median = {np.median(learned):.1f} s, max = {learned.max():.1f} s")
    print(f"    mean NEES = {nees.mean():.2f} (ideal 6), "
          f"below the 95% limit: {100 * inside:.1f}% (ideal 95%)")
    assert g_error.max() < 0.05 and inside > 0.90
    return nees


def plot_estimation(nees):
    t, x, sigma, _ = watch_flight(EARTH, seed=7)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        (axes[0, 0], 4, EARTH.g, "g [m/s^2]", "Gravity"),
        (axes[0, 1], 5, np.log(EARTH.rho0), "ln(rho0)", "Surface density (logarithm)"),
        (axes[1, 0], 6, 1000.0 / EARTH.H, "1000/H [1/km]", "Inverse scale height"),
    ]
    for ax, i, truth, label, title in panels:
        ax.fill_between(t, x[:, i] - 3 * sigma[:, i], x[:, i] + 3 * sigma[:, i],
                        alpha=0.25, label="3 sigma")
        ax.plot(t, x[:, i], label="estimate")
        ax.axhline(truth, color="black", ls="--", lw=1, label="truth")
        ax.set(xscale="log", xlabel="Time [s]", ylabel=label, title=title)
        ax.legend()

    ax = axes[1, 1]
    ax.plot(100 * PROGRESS, nees.mean(axis=0), "o-", label="mean over planets")
    low, high = chi2.ppf([0.025, 0.975], 6 * len(nees)) / len(nees)
    ax.axhspan(low, high, color="tab:green", alpha=0.25, label="95% band")
    ax.set(xlabel="Flight progress [%]", ylabel="NEES", ylim=(0, None),
           title="Filter honesty")
    ax.legend()
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("phase3_estimation.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    check_jacobian()
    plot_estimation(check_many_planets())