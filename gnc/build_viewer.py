"""Fly a few landings and pack them into one self-contained 3D web page.

Trajectory, attitude, terrain and landing point all come from the high-fidelity
simulator. Rocks, distant hills, exhaust and vehicle shape are decoration.
"""
import json
from pathlib import Path

import numpy as np

from pilots3d import EARTH_BELIEF, simulate_flight
from world3d import RigidVehicle, World, random_terrain

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "viewer" / "landing_3d.html"

RED = dict(low=[.66, .36, .22], high=[.40, .20, .14], dust=[.75, .45, .3],
           zenith=[.20, .13, .13], horizon=[.80, .56, .42], air=.55, fog=1.3e-5, relief=1.0, seed=11)
GREEN = dict(low=[.30, .46, .34], high=[.36, .33, .30], dust=[.6, .62, .5],
             zenith=[.12, .32, .55], horizon=[.66, .80, .84], air=1.0, fog=3.5e-5, relief=1.5, seed=23)
GREY = dict(low=[.46, .45, .47], high=[.27, .27, .31], dust=[.6, .6, .62],
            zenith=[.01, .01, .025], horizon=[.05, .055, .09], air=.05, fog=2e-6, relief=1.2, seed=5)
VIOLET = dict(low=[.47, .34, .52], high=[.27, .20, .36], dust=[.66, .55, .7],
              zenith=[.20, .12, .36], horizon=[.86, .60, .62], air=.9, fog=4e-5, relief=1.3, seed=37)
AMBER = dict(low=[.62, .50, .26], high=[.36, .27, .16], dust=[.75, .62, .38],
             zenith=[.10, .13, .20], horizon=[.62, .52, .36], air=.4, fog=1e-5, relief=1.6, seed=41)


def world(g, rho0, H, slope, seed, **more):
    rng = np.random.default_rng(seed)
    return World(g, rho0, H, lapse=0.1, ripple=(0.03, 3000.0, 1.0), cda_scale=1.06,
                 thrust_scale=0.99, imu_bias=(0.05, -0.03, 0.04),
                 terrain=random_terrain(rng, np.radians(slope)), **more)


HEAVY = world(18.0, 0.001, 4_000.0, 6.0, 5, gust=0.5)
SCENES = [
    ("Red desert: adaptive pilot", "adaptive",
     world(3.71, 0.02, 11_000.0, 6.0, 1, wind=(8.0, 3.0), gust=1.0), RED,
     "Thin air and low gravity. The ship learns the planet, coasts with the engine off, "
     "then brakes and picks a flat spot (the ring) between the dunes."),
    ("Green world: adaptive pilot", "adaptive",
     world(9.81, 1.225, 8_500.0, 5.0, 2, wind=(-6.0, 4.0), gust=1.5), GREEN,
     "An Earth-like planet with gusty wind. The air does most of the braking, so the "
     "engine starts late."),
    ("Heavy grey planet: adaptive pilot", "adaptive", HEAVY, GREY,
     "Almost no air and 18 m/s² of gravity: the hardest landing in the design range."),
    ("Heavy grey planet: rigid pilot", "rigid", HEAVY, GREY,
     "The same planet, but this pilot believes it is always on Earth. It brakes too late."),
    ("Windy violet world: adaptive pilot", "adaptive",
     world(7.0, 0.6, 9_000.0, 5.0, 4, wind=(14.0, -11.0), gust=2.0), VIOLET,
     "Wind of 18 m/s with strong gusts. The ship leans into the wind to stay over its target."),
    ("Impossible amber giant: adaptive pilot", "adaptive",
     world(28.0, 0.01, 8_000.0, 6.0, 6, wind=(5.0, 5.0), gust=1.0), AMBER,
     "Gravity of 28 m/s² is far beyond the design range: at first the engine cannot even lift "
     "the ship's weight. The pilot reports it long before contact."),
]


def pack(name, kind, w, look, about):
    vehicle = RigidVehicle()
    f = simulate_flight(kind, w, 7, vehicle)
    s, n = f.states, len(f.estimates)
    burning = np.flatnonzero(s[:, 14] > 1000.0)
    late = burning[f.t[burning] > 5.0]           # ignore the first cautious pulse
    keep = [i for i in range(n) if i % 5 == 0 or i >= late[0] - 10] + [len(s) - 1]
    k = np.minimum(keep, n - 1)                  # the last state has no estimate
    s = s[keep]
    ground = w.ground(s[:, 0], s[:, 1])
    series = {"t": f.t[keep], "x": s[:, 0], "y": s[:, 1], "z": s[:, 2],
              "h": np.maximum(s[:, 2] - ground, 0.0), "vx": s[:, 3], "vy": s[:, 4], "vz": s[:, 5],
              "q0": s[:, 6], "q1": s[:, 7], "q2": s[:, 8], "q3": s[:, 9],
              "fuel": np.maximum(s[:, 13] - vehicle.dry_mass, 0.0), "thrust": s[:, 14],
              "ghat": np.full(len(keep), EARTH_BELIEF.g) if kind == "rigid" else f.estimates[k, 0],
              "gsig": f.estimates[k, 1], "wx": f.estimates[k, 2], "wy": f.estimates[k, 3]}
    print(f"{name:40s} {'LANDED' if f.success else 'CRASHED'}  vz = {s[-1, 5]:.2f} m/s, "
          f"slope {np.degrees(f.slope):.1f} deg, {', '.join(f.reasons)}")
    return {"name": name, "about": about, "look": look, "g": w.g, "rigid": kind == "rigid",
            "wind": float(np.hypot(*w.wind)), "terrain": w.terrain.tolist(),
            "target": None if f.target is None else f.target.tolist(),
            "warning": None if kind == "rigid" else f.warning_time,
            "success": f.success, "reasons": f.reasons, "ignition": float(f.t[late[0]]),
            **{key: np.round(v, 5).tolist() for key, v in series.items()}}


if __name__ == "__main__":
    flights = [pack(*scene) for scene in SCENES]
    template = (HERE / "viewer_template.html").read_text(encoding="utf-8")
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(template.replace("/*FLIGHTS*/", json.dumps(flights)), encoding="utf-8")
    print(f"Written {OUTPUT} ({OUTPUT.stat().st_size / 1e6:.1f} MB)")
