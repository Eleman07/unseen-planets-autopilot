"""Phase 4: guidance and control use only the estimates, never the truth."""
import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps
from autopilot import Guidance, PlanetBelief
from monte_carlo import RESULTS
from phase2_landing import EARTH, PLANETS
from pilots import SensorPilot, simulate_landing
from sensors import SensorNoise
from vehicle import Vehicle


def check_no_truth(flight):
    """A fresh pilot, given only the recorded readings, must repeat every command."""
    pilot = SensorPilot(Vehicle(), SensorNoise())
    commands = np.array([pilot.step(z).copy() for z in flight.readings])
    assert np.array_equal(commands, flight.thrusts)
    print("[1] Commands reproduced from sensor readings alone: the truth is never used")


def plot_flight(flight, planet):
    ps.apply()
    guidance = Guidance(Vehicle())
    t, s, est = flight.t[:-1], flight.states[:-1], flight.estimates
    v_ref = [guidance.reference(x[1], x[3], m, PlanetBelief(x[4], 1, 1, sg[4]))[0]
             for x, sg, m in zip(est, flight.sigmas, s[:, 4])]
    fig, axes = plt.subplots(2, 2, figsize=(7, 5))
    ax = axes[0, 0]
    ax.plot(s[:, 3], s[:, 1] / 1000, color=ps.BLUE, label="Vehicle")
    learned = t > 1.5   # before this the profile still jumps around
    ax.plot(np.array(v_ref)[learned], s[learned, 1] / 1000, "--", color=ps.ORANGE, label="Braking profile")
    ax.set(xlim=(-260, 5), xlabel="Vertical velocity, m/s", ylabel="Altitude, km",
           title="a) Coast, then brake")
    ax.legend()
    ax = axes[0, 1]
    ax.plot(t, np.linalg.norm(flight.thrusts, axis=1) / 1000, color=ps.BLUE)
    ax.axhline(250, color=ps.MUTED, ls="--", lw=1)
    ax.text(25, 243, "maximum thrust", color=ps.MUTED, va="top", fontsize=9)
    ax.set(xlabel="Time, s", ylabel="Thrust, kN", title="b) Engine")
    ax = axes[1, 0]
    ax.fill_between(t, est[:, 4] - 3 * flight.sigmas[:, 4],
                    est[:, 4] + 3 * flight.sigmas[:, 4], color=ps.BLUE, alpha=0.2,
                    lw=0, label=r"$\pm3\sigma$")
    ax.plot(t, est[:, 4], color=ps.BLUE, label="Estimate")
    ax.axhline(planet.g, color=ps.INK, ls="--", lw=1, label="Truth")
    ax.set(xlim=(0, 4), xlabel="Time, s", ylabel=r"Gravity, m/s$^2$",
           title="c) Learning gravity")
    ax.legend()
    ax = axes[1, 1]
    last = t > t[-1] - 12
    ax.plot(t[last], s[last, 3], color=ps.BLUE, label="Vertical")
    ax.plot(t[last], s[last, 2], color=ps.ORANGE, label="Horizontal")
    ax.set(xlabel="Time, s", ylabel="Velocity, m/s", title="d) Last 12 seconds")
    ax.legend()
    RESULTS.mkdir(exist_ok=True)
    fig.savefig(RESULTS / "phase4_closed_loop.png")


if __name__ == "__main__":
    flight = simulate_landing("adaptive", EARTH, Vehicle(), seed=7)
    check_no_truth(flight)
    print("[2] Closed-loop landings:")
    for name, planet in PLANETS.items():
        f = simulate_landing("adaptive", planet, Vehicle(), seed=7)
        print(f"  {name:17s} {'LANDED' if f.success else 'CRASHED':8s} "
              f"vh = {f.states[-1, 3]:6.2f} m/s  vx = {f.states[-1, 2]:5.2f} m/s  "
              f"fuel left = {f.fuel_left:6.0f} kg")
        assert f.success
    plot_flight(flight, EARTH)
