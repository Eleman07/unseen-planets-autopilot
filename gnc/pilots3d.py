"""Closed-loop flights in the high-fidelity world, for the same three pilots."""
from dataclasses import dataclass, field

import numpy as np

from autopilot import PlanetBelief
from autopilot3d import Autopilot3D
from ekf3d import G, P, V, PlanetEKF3D
from world3d import (DT, GUST_TIME, RigidVehicle, SensorNoise3D, landing_report,
                     random_arrival, read_sensors, rotation, scan_terrain, step)

EARTH_BELIEF = PlanetBelief(9.81, 1.225, 8500.0, 0.0, np.zeros(2))
FORECAST_PERIOD = 40           # control cycles between two forecasts (2 s)
FIRST_FORECAST = 100           # wait 5 s, until gravity is known


def body_axes(axis):
    """Two axes normal to the thrust axis; roll does not matter for pointing."""
    x = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(axis, x), axis])


class SensorPilot3D:
    """The flight software: sensor readings in, thrust and torque out."""

    def __init__(self, vehicle, noise, fixed_belief=None):
        self.vehicle, self.noise, self.fixed = vehicle, noise, fixed_belief
        self.autopilot = Autopilot3D(vehicle, DT)
        self.ekf, self.throttle, self.cycle = None, 0.0, 0
        self.bad_forecasts, self.warning_time = 0, None

    def wants_scan(self):
        return self.ekf is not None and self.autopilot.wants_scan(self.ekf.height)

    def scan_area(self):
        return self.autopilot.scan_area(self.ekf.height, self.ekf.x[V])

    def receive_scan(self, offsets, slopes):
        center, _ = self.scan_area()
        self.autopilot.choose_target(self.ekf.x[P], offsets, slopes, center)

    def step(self, reading, body):
        if self.ekf is None:
            self.ekf = PlanetEKF3D(reading, self.vehicle, self.noise)
        else:
            self.ekf.predict(self.throttle, reading["axis"], DT)
            self.ekf.update(reading)
        e = self.ekf
        belief = self.fixed or e.belief()
        self.throttle, torque = self.autopilot.command(
            e.x[P], e.height, e.x[V], e.m, e.thrust, reading["axis"], reading["omega"],
            body, belief)
        if e.m <= self.vehicle.dry_mass:
            self.throttle = e.thrust = 0.0
        self.cycle += 1
        if (self.warning_time is None and self.cycle >= FIRST_FORECAST
                and self.cycle % FORECAST_PERIOD == 0 and e.height > 20.0):
            fuel, speed = self.autopilot.forecast(e.x[2], e.height, e.x[V], e.m, belief)
            bad = fuel < self.autopilot.FUEL_MARGIN or speed < -2.0
            self.bad_forecasts = self.bad_forecasts + 1 if bad else 0
            if self.bad_forecasts == 2:
                self.warning_time = self.cycle * DT
        return self.throttle, torque


@dataclass
class Flight3D:
    t: np.ndarray
    states: np.ndarray
    success: bool
    reasons: list
    fuel_left: float
    slope: float = 0.0
    warning_time: float = None
    nees: np.ndarray = None        # over [height, velocity (3), g]
    estimates: np.ndarray = None   # rows of [g, sigma g, wind x, wind y, height]
    target: np.ndarray = None      # chosen landing point in true coordinates
    readings: list = field(default_factory=list)


def simulate_flight(kind, world, seed, vehicle=RigidVehicle(), noise=SensorNoise3D(),
                    max_time=2500.0, keep_readings=False):
    """'kind' is 'rigid', 'adaptive' or 'oracle'. Same seed, same world and gusts."""
    arrival, gusts, rng = (np.random.default_rng([seed, i]) for i in range(3))
    s = random_arrival(arrival, world, vehicle)
    pilot = None
    if kind == "oracle":
        autopilot, throttle = Autopilot3D(vehicle, DT), 0.0
    else:
        pilot = SensorPilot3D(vehicle, noise, EARTH_BELIEF if kind == "rigid" else None)
        autopilot = pilot.autopilot
    keep, spread = np.exp(-DT / GUST_TIME), np.sqrt(1 - np.exp(-2 * DT / GUST_TIME))
    gust = world.gust * gusts.standard_normal(2)
    states, nees, estimates, readings = [s], [], [], []
    target, landed = None, False
    for i in range(round(max_time / DT)):
        height = s[2] - world.ground(s[0], s[1])
        wind = world.wind_at(height, gust)
        R = rotation(s[6:10])
        if pilot is None:
            # The oracle gets the exact state and the exact local atmosphere
            rho_here = world.density(s[2]) * world.cda_scale
            belief = PlanetBelief(world.g, rho_here * np.exp(s[2] / world.H), world.H,
                                  0.0, wind[:2])
            if autopilot.wants_scan(height):
                center, reach = autopilot.scan_area(height, s[3:6])
                autopilot.choose_target(s[:3], *scan_terrain(s, world, center, reach), center)
                target = autopilot.target.copy()
            throttle, torque = autopilot.command(s[:3], height, s[3:6], s[13],
                                                 world.thrust_scale * s[14], R[:, 2],
                                                 s[10:13], R, belief)
            throttle = min(throttle / world.thrust_scale, vehicle.max_thrust)
        else:
            reading = read_sensors(s, wind, world, vehicle, noise, rng, perfect_link=i == 0)
            if pilot.wants_scan():
                offsets, slopes = scan_terrain(s, world, *pilot.scan_area(), rng)
                pilot.receive_scan(offsets, slopes)
                target = s[:2] + autopilot.target - pilot.ekf.x[:2]
                if keep_readings:
                    readings.append(("scan", offsets, slopes))
            throttle, torque = pilot.step(reading, R)
            if keep_readings:
                readings.append(("sensors", reading, R, throttle, torque.copy()))
            # Scoring only, invisible to the pilot
            e = pilot.ekf
            C = np.zeros((5, len(e.x)))
            C[0, 2], C[0, 14] = 1.0, -1.0
            C[1:4, V] = np.eye(3)
            C[4, G] = 1.0
            error = C @ e.x - np.array([height, *s[3:6], world.g])
            nees.append(error @ np.linalg.solve(C @ e.P @ C.T, error))
            estimates.append([e.x[G], np.sqrt(e.P[G, G]), e.x[12], e.x[13], e.height])
        if s[13] <= vehicle.dry_mass:
            throttle = 0.0
            s[14] = 0.0                    # empty tank: the engine stops at once
        new = step(s, throttle, torque, wind, world, vehicle)
        gust = keep * gust + spread * world.gust * gusts.standard_normal(2)
        new_height = new[2] - world.ground(new[0], new[1])
        if new_height <= 0.0:
            part = height / (height - new_height)
            states.append(s + part * (new - s))      # state at contact
            landed = True
            break
        s = new
        states.append(s)
    states = np.array(states)
    t = np.arange(len(states)) * DT
    if landed:
        t[-1] = t[-2] + part * DT
    success, reasons = landing_report(states[-1], world, vehicle)
    if not landed:
        success, reasons = False, ["never landed"]
    return Flight3D(t, states, success, reasons, states[-1, 13] - vehicle.dry_mass,
                    float(world.slope(*states[-1, :2])),
                    None if pilot is None else pilot.warning_time,
                    np.array(nees) if nees else None,
                    np.array(estimates) if estimates else None, target, readings)
