# Autopilot for never-seen planets

A simulated spacecraft lands on random planets without knowing their gravity or
atmosphere. It learns both during the descent with an extended Kalman filter, then
brakes with an LQR controller. Python only, no hardware.

![3D replay of a landing](screenshots/3d_red_desert.png)

## Results

| Test, 1000 planets each | Rigid | Adaptive | Oracle |
|---|---|---|---|
| Planar model, gravity 1 to 18 m/s² | 71.9% | **100%** | 100% |
| High-fidelity model, gravity 1 to 18 m/s² | 44.8% | **99.8%** | 99.8% |
| High-fidelity model, gravity up to 30 m/s² | 27.1% | **84.8%** | 84.8% |

On the extreme planets, the pilot warned in advance of 148 of its 152 crashes, with
29 false alarms in 848 landings.

Every number comes from planets used only once, after the code was frozen.
The *oracle* is a reference pilot that knows the true planet. The *rigid* pilot
believes it is always on Earth. The high-fidelity model adds 3D rigid-body motion,
engine lag, terrain, gusts, sensor faults, and an atmosphere that differs from the
one the filter assumes.

| | |
|---|---|
| ![Disturbances one at a time](screenshots/plot_disturbances.png) | ![A complete flight](screenshots/plot_flight.png) |
| ![Beyond the design range](screenshots/plot_extreme_gravity.png) | ![Rigid pilot about to crash](screenshots/3d_rigid_crash.png) |

The `screenshots` folder has more views.

## Start here

- `viewer/landing_3d.html`: 3D replay of six flights. Download it and double-click to open.
- `report/gnc_technical_paper.pdf`: technical paper on the GNC architecture.

## Run it

```
pip install -r requirements.txt
python -m pytest tests                       # automatic checks
python gnc/vertical_fall.py                  # phase 1: fall
python gnc/phase2_landing.py                 # phase 2: oracle landing
python gnc/phase3_estimation.py              # phase 3: filter
python gnc/phase4_closed_loop.py             # phase 4: closed loop
python gnc/phase5_thousand_planets.py dev    # phase 5: development planets
python gnc/phase6_extensions.py dev          # phase 6: bias and wind
python gnc/phase7_high_fidelity.py dev       # phase 7: 3D vehicle, terrain, faults
python gnc/build_viewer.py                   # rebuild the 3D page
python gnc/build_report.py                   # rebuild the paper (needs Chrome or Edge)
```

`phase5`, `phase6` and `phase7` also accept `final`, which uses the second group of
planets. Those are meant to be used once: the scripts refuse to overwrite the
saved final results. Use `phase5_thousand_planets.py plot` to redraw the figures.

## Files

| File | Role |
|---|---|
| `simulator.py`, `sensors.py`, `planet_generator.py` | The truth: physics, noisy sensors, random planets |
| `ekf.py` | Navigation: estimates the flight state and the planet |
| `autopilot.py` | Guidance (coast, then brake) and LQR control |
| `pilots.py` | Rigid, adaptive and oracle pilots |
| `world3d.py` | High-fidelity truth: rigid body, terrain, gusts, sensor faults |
| `ekf3d.py`, `autopilot3d.py`, `pilots3d.py` | High-fidelity navigation, guidance, control and flights |
| `monte_carlo.py` | Campaigns and statistics |
| `compare_scale_height.py` | Why the filter uses 1/H and not ln(H) |
| `viewer_template.html`, `report_template.html` | Sources of the 3D page and of the paper |

## Limits

This is a study of algorithms in simulation, not flight software. The engine can
throttle from zero to maximum and restart freely, the terrain has no rocks or cliffs,
and leg contact is not simulated. The paper lists the limits in Section X.
