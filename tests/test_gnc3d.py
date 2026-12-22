"""Checks of the high-fidelity version."""
import ast
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

GNC = Path(__file__).resolve().parent.parent / "gnc"
sys.path.insert(0, str(GNC))

from autopilot3d import Autopilot3D, attitude_lqr, velocity_lqr  # noqa: E402
from ekf3d import N, PlanetEKF3D  # noqa: E402
from phase7_high_fidelity import CALM  # noqa: E402
from pilots3d import SensorPilot3D, simulate_flight  # noqa: E402
from simulator import Planet, fly  # noqa: E402
from vehicle import G0, Vehicle  # noqa: E402
from world3d import (DT, RigidVehicle, SensorNoise3D, World, random_world,  # noqa: E402
                     read_sensors, rotation, step)

V, NOISE = RigidVehicle(), SensorNoise3D()
CALM_AIR = np.zeros(3)


def start(z=10_000.0, v=(50.0, 0.0, -200.0), q=(1, 0, 0, 0), omega=(0, 0, 0), thrust=0.0):
    return np.array([0, 0, z, *v, *q, *omega, V.mass0, thrust], dtype=float)


def test_matches_the_planar_simulator():
    """Without the new effects, the 3D fall equals the first version."""
    world = World(9.81, 1.225, 8500.0)
    s = start()
    for _ in range(600):
        s = step(s, 0.0, np.zeros(3), CALM_AIR, world, V)
    _, planar, _ = fly([0, 10_000, 50, -200, V.mass0], Planet(9.81, 1.225, 8500.0), Vehicle(),
                       lambda x: np.zeros(2), DT, 30.0)
    assert np.allclose([s[0], s[2], s[3], s[5]], planar[-1, :4], atol=1e-6)


def test_torque_free_rotation_conserves_momentum_and_energy():
    world, s = World(0.0, 0.0, 8500.0), start(v=(0, 0, 0), omega=(0.3, -0.2, 0.5))
    J = V.inertia(V.mass0)
    momentum = rotation(s[6:10]) @ (J * s[10:13])
    energy = s[10:13] @ (J * s[10:13])
    for _ in range(1000):
        s = step(s, 0.0, np.zeros(3), CALM_AIR, world, V)
    assert np.allclose(rotation(s[6:10]) @ (J * s[10:13]), momentum, rtol=1e-4)
    assert s[10:13] @ (J * s[10:13]) == pytest.approx(energy, rel=1e-5)


def test_engine_lag_and_rocket_equation():
    world, s = World(0.0, 0.0, 8500.0), start(v=(0, 0, 0))
    s = step(s, 1e5, np.zeros(3), CALM_AIR, world, V, dt=0.2 / 4)
    assert s[14] == pytest.approx(1e5 * (1 - np.exp(-0.25)), rel=1e-4)
    for _ in range(400):
        s = step(s, 1e5, np.zeros(3), CALM_AIR, world, V)
    assert s[5] == pytest.approx(V.isp * G0 * np.log(V.mass0 / s[13]), abs=1e-6)


def test_terrain_slope_matches_finite_differences():
    world = random_world(np.random.default_rng(1))
    d = 1e-3
    for x, y in np.random.default_rng(2).uniform(-3000, 3000, (20, 2)):
        gx = (world.ground(x + d, y) - world.ground(x - d, y)) / (2 * d)
        gy = (world.ground(x, y + d) - world.ground(x, y - d)) / (2 * d)
        assert world.slope(x, y) == pytest.approx(np.arctan(np.hypot(gx, gy)), abs=1e-5)


def test_regulators_are_stable():
    for K, A, B in (velocity_lqr(DT, 0.2, 2, 1, 2), velocity_lqr(DT, 0.8, 3, 1, 1),
                    attitude_lqr(DT)):
        assert np.all(np.abs(np.linalg.eigvals(A - B @ K[None])) < 1)


def test_attitude_loop_turns_the_vehicle():
    world, pilot, s = World(0.0, 0.0, 8500.0), Autopilot3D(V, DT), start(v=(0, 0, 0))
    goal = np.array([np.sin(0.4), 0.0, np.cos(0.4)])
    for _ in range(160):
        R = rotation(s[6:10])
        s = step(s, 0.0, pilot.point(goal, R[:, 2], s[10:13], R, s[13]), CALM_AIR, world, V)
    assert np.degrees(np.arccos(rotation(s[6:10])[:, 2] @ goal)) < 0.5


def test_filter_jacobian():
    world = random_world(np.random.default_rng(3))
    ekf = PlanetEKF3D(read_sensors(start(), CALM_AIR, world, V, NOISE,
                                   np.random.default_rng(0), True), V, NOISE)
    ekf.x[12:14] = [8.0, -5.0]
    J = ekf.drag_acc(ekf.x, ekf.m)[1]
    for i in range(N):
        d = np.zeros(N)
        d[i] = 1e-5 * max(1, abs(ekf.x[i]))
        numeric = (ekf.drag_acc(ekf.x + d, ekf.m)[0] - ekf.drag_acc(ekf.x - d, ekf.m)[0]) / (2 * d[i])
        assert np.allclose(J[:, i], numeric, atol=1e-5)


def test_filter_survives_missing_and_wild_readings():
    world = replace(random_world(np.random.default_rng(3)), **CALM)
    rng = np.random.default_rng(0)
    ekf = PlanetEKF3D(read_sensors(start(), CALM_AIR, world, V, NOISE, rng), V, NOISE)
    s = start()
    for i in range(200):
        s = step(s, 0.0, np.zeros(3), CALM_AIR, world, V)
        z = read_sensors(s, CALM_AIR, world, V, NOISE, rng)
        if i == 150:
            z["radar"] *= 2
        if i in (160, 161):
            z["velocity"] = np.full(3, np.nan)
        ekf.predict(0.0, z["axis"], DT)
        ekf.update(z)
    assert ekf.x[6] == pytest.approx(world.g, abs=0.1)
    assert ekf.height == pytest.approx(s[2], abs=15)


def test_flight_software_does_not_import_the_truth():
    for name in ("autopilot3d.py", "ekf3d.py"):
        tree = ast.parse((GNC / name).read_text(encoding="utf-8"))
        used = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not used & {"world3d", "simulator", "pilots3d", "sensors"}


def test_commands_depend_only_on_readings():
    seed = 20_001
    world = random_world(np.random.default_rng([seed, 9]))
    flight = simulate_flight("adaptive", world, seed, keep_readings=True)
    assert flight.success
    pilot = SensorPilot3D(V, NOISE)
    for entry in flight.readings:
        if entry[0] == "scan":
            pilot.receive_scan(*entry[1:])
        else:
            throttle, torque = pilot.step(entry[1], entry[2])
            assert throttle == entry[3] and np.array_equal(torque, entry[4])


def test_warning_on_an_impossible_planet():
    hard = replace(random_world(np.random.default_rng(5)), **{**CALM, "g": 29.0, "rho0": 0.002})
    easy = replace(hard, g=5.0)
    bad, good = (simulate_flight("adaptive", w, 11) for w in (hard, easy))
    assert not bad.success and bad.warning_time is not None and bad.warning_time < bad.t[-1] - 20
    assert good.success and good.warning_time is None
