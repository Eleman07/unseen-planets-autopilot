"""The three competitors and the closed-loop flight harness.

A pilot receives sensor readings and returns a thrust. Only the oracle is given
the truth. 'simulate_landing' is the simulator side: it owns the true planet.
"""
from dataclasses import dataclass

import numpy as np

from autopilot import Autopilot, PlanetBelief
from ekf import PlanetEKF
from sensors import SensorNoise, read_sensors
from simulator import fly, landing_result

DT = 0.05
STATE0 = (0.0, 10_000.0, 50.0, -200.0, 10_000.0)   # [x, h, vx, vh, m]
LEARNING_TIME = 5.0   # warnings before this are only due to ignorance [s]
EARTH_BELIEF = PlanetBelief(g=9.81, rho0=1.225, H=8500.0)


class SensorPilot:
    """Adaptive pilot; with 'fixed_belief' it becomes the rigid pilot.

    Both use the same navigation filter. The rigid one ignores what the filter
    learned about the planet, so the comparison isolates the value of adapting.
    """

    def __init__(self, vehicle, noise, fixed_belief=None, **ekf_options):
        self.vehicle, self.noise = vehicle, noise
        self.fixed_belief = fixed_belief
        self.ekf_options = ekf_options
        self.autopilot = Autopilot(vehicle, DT)
        self.ekf = None
        self.thrust = np.zeros(2)

    def step(self, reading):
        if self.ekf is None:
            self.ekf = PlanetEKF(reading, self.vehicle, self.noise, **self.ekf_options)
        else:
            self.ekf.predict(self.thrust, DT)
            self.ekf.update(reading, self.thrust)
        belief = self.fixed_belief or self.ekf.belief()
        state = np.append(self.ekf.x[:4], self.ekf.m)
        self.thrust = self.autopilot.command(state, belief)
        if self.ekf.m <= self.vehicle.dry_mass:
            self.thrust = np.zeros(2)   # the pilot knows when the tank is empty
        return self.thrust


@dataclass
class Flight:
    t: np.ndarray
    states: np.ndarray
    thrusts: np.ndarray
    success: bool
    fuel_left: float
    warned: bool = False           # 'landing not guaranteed' after LEARNING_TIME
    estimates: np.ndarray = None   # filter state history
    sigmas: np.ndarray = None
    nees: np.ndarray = None        # over [h, vx, vh, g, ln rho0, 1000/H]
    readings: np.ndarray = None


def simulate_landing(kind, planet, vehicle, seed=0, noise=SensorNoise(),
                     imu_bias=(0.0, 0.0), **ekf_options):
    """Fly one landing. 'kind' is 'rigid', 'adaptive' or 'oracle'."""
    if kind == "oracle":
        autopilot = Autopilot(vehicle, DT)
        belief = PlanetBelief(planet.g, planet.rho0, planet.H, wind=planet.wind)
        t, states, thrusts = fly(STATE0, planet, vehicle,
                                 lambda s: autopilot.command(s, belief), DT)
        success, fuel = landing_result(states[-1], vehicle)
        return Flight(t, states, thrusts, success, fuel)

    rng = np.random.default_rng(seed)
    pilot = SensorPilot(vehicle, noise,
                        EARTH_BELIEF if kind == "rigid" else None, **ekf_options)
    truth_params = np.array([planet.g, np.log(planet.rho0), 1000.0 / planet.H])
    log_x, log_sigma, log_nees, log_z, log_ok = [], [], [], [], []

    def controller(state):
        reading = read_sensors(state, pilot.thrust, planet, vehicle, noise, rng, imu_bias)
        thrust = pilot.step(reading)          # the pilot sees only the reading
        # Everything below is scoring, invisible to the pilot
        ekf = pilot.ekf
        error = ekf.x[1:7] - np.concatenate([state[1:4], truth_params])
        log_x.append(ekf.x.copy())
        log_sigma.append(np.sqrt(np.diag(ekf.P)))
        log_nees.append(error @ np.linalg.solve(ekf.P[1:7, 1:7], error))
        log_z.append(reading)
        log_ok.append(pilot.autopilot.guaranteed)
        return thrust

    t, states, thrusts = fly(STATE0, planet, vehicle, controller, DT)
    success, fuel = landing_result(states[-1], vehicle)
    warned = not all(log_ok[round(LEARNING_TIME / DT):])
    return Flight(t, states, thrusts, success, fuel, warned,
                  np.array(log_x), np.array(log_sigma), np.array(log_nees),
                  np.array(log_z))
