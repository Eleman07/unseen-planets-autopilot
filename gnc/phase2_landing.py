"""Phase 2: the oracle lands using the true state and the true planet."""
import matplotlib.pyplot as plt
import numpy as np

import vertical_fall
from autopilot import Autopilot, PlanetBelief, design_lqr
from simulator import Planet, fly, landing_result
from vehicle import G0, Vehicle

DT = 0.05
STATE0 = [0.0, 10_000.0, 50.0, -200.0, 10_000.0]   # [x, h, vx, vh, m]
EARTH = Planet(g=9.81, rho0=1.225, H=8500.0)
PLANETS = {
    "Earth-like": EARTH,
    "Mars-like": Planet(g=3.71, rho0=0.02, H=11_000.0),
    "Light, thin air": Planet(g=1.0, rho0=0.001, H=4_000.0),
    "Heavy, thin air": Planet(g=18.0, rho0=0.001, H=4_000.0),
    "Heavy, thick air": Planet(g=18.0, rho0=10.0, H=20_000.0),
}


def check_against_phase1(vehicle):
    state0 = [0.0, 10_000.0, 0.0, -200.0, vehicle.mass0]
    _, states, _ = fly(state0, EARTH, vehicle, lambda s: np.zeros(2), DT)
    _, h, v = vertical_fall.simulate(10_000.0, -200.0, EARTH,
                                     vertical_fall.Vehicle(), 300.0, DT)
    err = max(np.max(np.abs(states[:, 1] - h)), np.max(np.abs(states[:, 3] - v)))
    print(f"[1] Engine off vs Phase 1: max difference = {err:.1e}")
    assert err < 1e-6


def check_rocket_equation(vehicle):
    # No gravity, no air: delta-v must match Tsiolkovsky
    empty_space = Planet(g=0.0, rho0=0.0, H=8500.0)
    state0 = [0.0, 1000.0, 0.0, 0.0, vehicle.mass0]
    _, states, _ = fly(state0, empty_space, vehicle,
                       lambda s: np.array([0.0, vehicle.max_thrust]), DT, 20.0)
    exact = vehicle.isp * G0 * np.log(vehicle.mass0 / states[-1, 4])
    err = abs(states[-1, 3] - exact)
    print(f"[2] Rocket equation: delta-v = {exact:.2f} m/s, error = {err:.1e} m/s")
    assert err < 1e-6


def check_lqr():
    K, A, B = design_lqr(DT)
    poles = np.abs(np.linalg.eigvals(A - B @ K[None, :]))
    print(f"[3] LQR: K = [{K[0]:.3f}, {K[1]:.3f}], |poles| = {np.round(poles, 3)}")
    assert np.all(poles < 1.0)


def oracle_landing(planet, vehicle):
    pilot = Autopilot(vehicle, DT)
    belief = PlanetBelief(planet.g, planet.rho0, planet.H)   # the oracle's privilege
    return fly(STATE0, planet, vehicle, lambda s: pilot.command(s, belief), DT)


def plot_landing(vehicle, t, states, thrusts):
    guidance = Autopilot(vehicle, DT).guidance
    belief = PlanetBelief(EARTH.g, EARTH.rho0, EARTH.H)
    v_ref = [guidance.reference(s[1], s[3], s[4], belief)[0] for s in states]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.5))

    ax1.plot(states[:, 3], states[:, 1] / 1000, label="actual")
    ax1.plot(v_ref, states[:, 1] / 1000, "--", label="braking profile")
    ax1.set(xlabel="Vertical velocity [m/s]", ylabel="Altitude [km]",
            xlim=(-250, 5), title="Coast, then brake")
    ax1.legend()

    ax2.plot(t[:-1], np.linalg.norm(thrusts, axis=1) / 1000)
    ax2.axhline(vehicle.max_thrust / 1000, color="tab:red", ls="--", label="limit")
    ax2.set(xlabel="Time [s]", ylabel="Thrust [kN]", title="Engine")
    ax2.legend()

    ax3.plot(t, states[:, 2], label="horizontal")
    ax3.plot(t, states[:, 3], label="vertical")
    ax3.set(xlabel="Time [s]", ylabel="Velocity [m/s]", title="Velocity")
    ax3.legend()

    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("phase2_landing.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    vehicle = Vehicle()
    check_against_phase1(vehicle)
    check_rocket_equation(vehicle)
    check_lqr()

    print("\nOracle landings:")
    for name, planet in PLANETS.items():
        t, states, thrusts = oracle_landing(planet, vehicle)
        success, fuel = landing_result(states[-1], vehicle)
        _, _, vx, vh, _ = states[-1]
        print(f"  {name:17s} {'LANDED' if success else 'CRASHED':8s} "
              f"vh = {vh:6.2f} m/s  vx = {vx:5.2f} m/s  "
              f"fuel left = {fuel:6.0f} kg  t = {t[-1]:5.1f} s")
        assert success

    plot_landing(vehicle, *oracle_landing(EARTH, vehicle))