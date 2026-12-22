"""Phase 1: vertical fall with gravity and air drag.

Convention: h and v are positive UPWARD, so v < 0 during descent.
"""
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Planet:
    g: float      # gravity [m/s^2]
    rho0: float   # surface density [kg/m^3]
    H: float      # scale height [m]

    def density(self, h):
        return self.rho0 * np.exp(-h / self.H)


@dataclass(frozen=True)
class Vehicle:
    mass: float = 10_000.0   # [kg]
    CdA: float = 30.0        # [m^2]

    @property
    def beta(self):
        return self.mass / self.CdA

def derivative(state, planet, vehicle):
    """Return [dh/dt, dv/dt]."""
    h, v = state
    drag_acc = -0.5 * planet.density(h) * abs(v) * v / vehicle.beta
    return np.array([v, -planet.g + drag_acc])

def rk4_step(state, dt, planet, vehicle):
    k1 = derivative(state, planet, vehicle)
    k2 = derivative(state + 0.5 * dt * k1, planet, vehicle)
    k3 = derivative(state + 0.5 * dt * k2, planet, vehicle)
    k4 = derivative(state + dt * k3, planet, vehicle)
    return state + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(h0, v0, planet, vehicle, duration, dt=0.05):
    """Simulate for 'duration' seconds, stopping early at ground contact."""
    states = [np.array([h0, v0], dtype=float)]
    times = [0.0]
    for i in range(round(duration / dt)):
        old = states[-1]
        new = rk4_step(old, dt, planet, vehicle)
        if new[0] <= 0.0:
            # Contact: interpolate between the two steps to find h = 0
            frac = old[0] / (old[0] - new[0])
            states.append(old + frac * (new - old))
            times.append((i + frac) * dt)
            break
        states.append(new)
        times.append((i + 1) * dt)
    states = np.array(states)
    return np.array(times), states[:, 0], states[:, 1]


def terminal_speed(g, rho, beta):
    return np.sqrt(2 * beta * g / rho)


def check_vacuum(vehicle):
    planet = Planet(g=9.81, rho0=0.0, H=8500.0)
    t, h, v = simulate(10_000.0, -200.0, planet, vehicle, duration=20.0)
    err_v = np.max(np.abs(v - (-200.0 - planet.g * t)))
    err_h = np.max(np.abs(h - (10_000.0 - 200.0 * t - 0.5 * planet.g * t**2)))
    print(f"[1] Vacuum: v error = {err_v:.1e} m/s, h error = {err_h:.1e} m")
    assert err_v < 1e-8 and err_h < 1e-6


def check_constant_density(vehicle):
    # Infinite H: exp(-h/H) = 1, so density is constant
    planet = Planet(g=9.81, rho0=1.225, H=np.inf)
    t, _, v = simulate(10_000.0, 0.0, planet, vehicle, duration=60.0)
    vt = terminal_speed(planet.g, planet.rho0, vehicle.beta)
    err_v = np.max(np.abs(v - (-vt * np.tanh(planet.g * t / vt))))
    print(f"[2] Constant density: final v = {v[-1]:.3f} m/s, limit = {-vt:.3f} m/s, "
          f"max error = {err_v:.1e} m/s")
    assert abs(v[-1] + vt) < 0.01 and err_v < 1e-5
    
    
def plot_descent(vehicle):
    planet = Planet(g=9.81, rho0=1.225, H=8500.0)
    t, h, v = simulate(10_000.0, -200.0, planet, vehicle, duration=300.0)
    print(f"[3] Earth-like, exponential atmosphere: impact at t = {t[-1]:.1f} s, "
          f"v = {v[-1]:.1f} m/s")
    v_lim = -terminal_speed(planet.g, planet.density(h), vehicle.beta)
    plt.plot(v, h / 1000, label="simulated velocity")
    plt.plot(v_lim, h / 1000, "--", label="terminal velocity at local altitude")
    plt.xlabel("Vertical velocity [m/s]")
    plt.ylabel("Altitude [km]")
    plt.title("Unpowered fall, Earth-like planet")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("phase1_fall.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    vehicle = Vehicle()
    check_vacuum(vehicle)
    check_constant_density(vehicle)
    print("All checks passed.")
    plot_descent(vehicle)