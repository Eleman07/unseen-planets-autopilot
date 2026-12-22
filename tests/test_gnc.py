"""Automatic checks. Run from the project folder with: python -m pytest tests"""
import ast
import sys
from pathlib import Path

import numpy as np
import pytest

GNC = Path(__file__).resolve().parent.parent / "gnc"
sys.path.insert(0, str(GNC))

import vertical_fall  # noqa: E402
from autopilot import Autopilot, Guidance, PlanetBelief, design_lqr  # noqa: E402
from ekf import PlanetEKF  # noqa: E402
from monte_carlo import wilson  # noqa: E402
from phase2_landing import PLANETS  # noqa: E402
from pilots import DT, SensorPilot, simulate_landing  # noqa: E402
from planet_generator import random_planet  # noqa: E402
from sensors import SensorNoise, read_sensors  # noqa: E402
from simulator import Planet, derivative, fly  # noqa: E402
from vehicle import G0, Vehicle  # noqa: E402

V, NOISE = Vehicle(), SensorNoise()
EARTH = PLANETS["Earth-like"]
OPTIONS = {"estimate_bias": True, "estimate_wind": True}


def test_phase1_checks():
    vertical_fall.check_vacuum(vertical_fall.Vehicle())
    vertical_fall.check_constant_density(vertical_fall.Vehicle())


def test_engine_off_matches_phase1():
    _, s, _ = fly([0, 10_000, 0, -200, V.mass0], EARTH, V, lambda x: np.zeros(2), DT)
    _, h, v = vertical_fall.simulate(10_000, -200, EARTH, vertical_fall.Vehicle(), 300, DT)
    assert np.allclose(s[:, 1], h) and np.allclose(s[:, 3], v)


def test_rocket_equation():
    space = Planet(0.0, 0.0, 8500.0)
    _, s, _ = fly([0, 1000, 0, 0, V.mass0], space, V,
                  lambda x: np.array([0, V.max_thrust]), DT, 20.0)
    assert s[-1, 3] == pytest.approx(V.isp * G0 * np.log(V.mass0 / s[-1, 4]), abs=1e-6)


def test_time_step_is_small_enough():
    """Halving the step must not change an engine-off fall in the thickest air."""
    dense = Planet(1.0, 10.0, 20_000.0, wind=25.0)
    ends = [fly([0, 10_000, 50, -200, V.mass0], dense, V, lambda x: np.zeros(2),
                dt, 100.0)[1][-1] for dt in (DT, DT / 2)]
    assert np.allclose(ends[0], ends[1], atol=1e-3)


def test_lqr_is_stable_and_optimal():
    K, A, B = design_lqr(DT)
    assert np.all(np.abs(np.linalg.eigvals(A - B @ K[None])) < 1)

    def cost(gain):
        x, total = np.array([1.0, 1.0]), 0.0
        for _ in range(4000):
            u = -gain @ x
            total += x[0]**2 / 4 + x[1]**2 + u**2 / 4
            x = A @ x + B[:, 0] * u
        return total
    for change in ([0.1, 0], [-0.1, 0], [0, 0.1], [0, -0.1]):
        assert cost(K) < cost(K + change)


def test_thrust_and_tilt_limits():
    pilot = Autopilot(V)
    rng = np.random.default_rng(0)
    for wanted in rng.normal(0, 4e5, (2000, 2)):
        tx, th = pilot.limit(wanted)
        assert np.hypot(tx, th) <= V.max_thrust * (1 + 1e-9) and th >= 0
        assert abs(tx) <= th * np.tan(np.radians(V.max_tilt_deg)) + 1e-6


def test_guidance_is_more_careful_when_uncertain():
    guide = Guidance(V)
    sure = guide.reference(3000, -100, V.mass0, PlanetBelief(9.81, 1, 8000, 0.0))
    unsure = guide.reference(3000, -100, V.mass0, PlanetBelief(9.81, 1, 8000, 1.0))
    assert unsure[0] > sure[0]        # slower descent allowed
    assert not guide.reference(3000, -100, V.mass0, PlanetBelief(30, 1, 8000))[2]


def test_accelerometer_does_not_feel_gravity():
    vacuum = Planet(9.81, 0.0, 8500.0)
    quiet = SensorNoise(0, 0, 0, 0)
    z = read_sensors(np.array([0, 5000, 50, -200, 1e4]), np.zeros(2), vacuum, V, quiet,
                     np.random.default_rng(0))
    assert np.allclose(z[:2], 0)


def test_filter_model_matches_simulator():
    """With the true parameters, filter and simulator must give the same motion."""
    planet = Planet(7.0, 0.5, 9000.0, wind=12.0)
    state = np.array([0, 4000, 30, -150, 9000.0])
    thrust = np.array([2e4, 1e5])
    ekf = PlanetEKF(np.array([0, 1, 4000, 30, -150.0]), V, NOISE, **OPTIONS)
    x = np.array([0, 4000, 30, -150, 7.0, np.log(0.5), 1000 / 9000, 0, 0, 12.0])
    assert np.allclose(ekf.rates(x, thrust, 9000.0)[:4],
                       derivative(state, thrust, planet, V)[:4])


def test_filter_jacobian():
    ekf = PlanetEKF(np.array([0.1, 1, 9000, 50, -200.0]), V, NOISE, **OPTIONS)
    ekf.x[9] = 8.0
    J = ekf.drag_acc(ekf.x, ekf.m)[1]
    for i in range(10):
        d = np.zeros(10)
        d[i] = 1e-5 * max(1, abs(ekf.x[i]))
        numeric = (ekf.drag_acc(ekf.x + d, ekf.m)[0]
                   - ekf.drag_acc(ekf.x - d, ekf.m)[0]) / (2 * d[i])
        assert np.allclose(J[:, i], numeric, atol=1e-6)


def test_flight_software_does_not_import_the_truth():
    for name in ("autopilot.py", "ekf.py", "vehicle.py"):
        tree = ast.parse((GNC / name).read_text(encoding="utf-8"))
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import)
                     for a in n.names}
        assert not imported & {"simulator", "sensors", "planet_generator", "pilots"}


@pytest.mark.parametrize("name", PLANETS)
def test_closed_loop_landing(name):
    flight = simulate_landing("adaptive", PLANETS[name], V, seed=3)
    assert flight.success
    # The same readings, without any planet, must reproduce every command
    pilot = SensorPilot(V, NOISE)
    commands = np.array([pilot.step(z).copy() for z in flight.readings])
    assert np.array_equal(commands, flight.thrusts)


def test_extended_filter_with_bias_and_wind():
    planet = Planet(6.0, 0.3, 9000.0, wind=15.0)
    f = simulate_landing("adaptive", planet, V, 4, imu_bias=(0.06, -0.05), **OPTIONS)
    assert f.success
    assert f.estimates[-1, 9] == pytest.approx(15.0, abs=0.5)
    assert np.allclose(f.estimates[-1, 7:9], [0.06, -0.05], atol=0.01)


def test_generator_is_repeatable_and_in_range():
    a, b = (random_planet(np.random.default_rng(5)) for _ in range(2))
    assert a == b and 1 <= a.g <= 18 and 1e-3 <= a.rho0 <= 10 and 4e3 <= a.H <= 2e4


def test_wilson_interval():
    low, high = wilson(900, 1000)
    assert low == pytest.approx(0.8799, abs=2e-3) and high == pytest.approx(0.9171, abs=2e-3)
    assert wilson(1000, 1000)[1] == pytest.approx(1.0) and wilson(1000, 1000)[0] < 1
