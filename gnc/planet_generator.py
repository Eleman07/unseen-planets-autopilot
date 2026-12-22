"""Random planets. Simulator side only: the autopilot must not import this."""
import numpy as np

from ekf import G_RANGE, H_RANGE, RHO0_RANGE
from simulator import Planet


def random_planet(rng, g_range=G_RANGE, max_wind=0.0):
    return Planet(
        g=rng.uniform(*g_range),
        rho0=np.exp(rng.uniform(*np.log(RHO0_RANGE))),   # logarithmic
        H=rng.uniform(*H_RANGE),
        wind=rng.uniform(-max_wind, max_wind),
    )
