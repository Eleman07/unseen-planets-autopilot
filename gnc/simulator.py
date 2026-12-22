"""Planar flight simulator. This is the only module that knows the true Planet.

State: [x, h, vx, vh, m], with h and vh positive upward.
"""
from dataclasses import dataclass

import numpy as np

from vehicle import G0


@dataclass(frozen=True)
class Planet:
    g: float      # gravity [m/s^2]
    rho0: float   # surface density [kg/m^3]
    H: float      # scale height [m]
    wind: float = 0.0   # constant horizontal wind [m/s]

    def density(self, h):
        return self.rho0 * np.exp(-h / self.H)


def drag_force(h, v, planet, vehicle):
    air = v - np.array([planet.wind, 0.0])   # velocity relative to the air
    return -0.5 * planet.density(h) * vehicle.CdA * np.linalg.norm(air) * air


def derivative(state, thrust, planet, vehicle):
    _, h, vx, vh, m = state
    v = np.array([vx, vh])
    acc = (thrust + drag_force(h, v, planet, vehicle)) / m + np.array([0.0, -planet.g])
    m_dot = -np.linalg.norm(thrust) / (vehicle.isp * G0)
    return np.array([vx, vh, acc[0], acc[1], m_dot])


def rk4_step(state, thrust, dt, planet, vehicle):
    k1 = derivative(state, thrust, planet, vehicle)
    k2 = derivative(state + 0.5 * dt * k1, thrust, planet, vehicle)
    k3 = derivative(state + 0.5 * dt * k2, thrust, planet, vehicle)
    k4 = derivative(state + dt * k3, thrust, planet, vehicle)
    return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def fly(state0, planet, vehicle, controller, dt=0.05, max_time=3000.0):
    """Fly until ground contact. 'controller' maps a state to a thrust vector."""
    states = [np.array(state0, dtype=float)]
    times, thrusts = [0.0], []
    for i in range(round(max_time / dt)):
        old = states[-1]
        thrust = np.asarray(controller(old), dtype=float)
        if old[4] <= vehicle.dry_mass:
            thrust = np.zeros(2)  # out of fuel
        thrusts.append(thrust)
        new = rk4_step(old, thrust, dt, planet, vehicle)
        if new[1] <= 0.0:
            # Record the velocity AT contact, before anything resets it
            frac = old[1] / (old[1] - new[1])
            states.append(old + frac * (new - old))
            times.append((i + frac) * dt)
            break
        states.append(new)
        times.append((i + 1) * dt)
    return np.array(times), np.array(states), np.array(thrusts)


def landing_result(state, vehicle):
    """Return (success, fuel left) from the final state."""
    _, h, vx, vh, m = state
    fuel = m - vehicle.dry_mass
    success = abs(h) < 1e-6 and abs(vh) <= 2.0 and abs(vx) <= 1.0 and fuel > 0.0
    return bool(success), fuel