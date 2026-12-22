"""Noisy sensors. Only the simulator side calls them, using the true state."""
from dataclasses import dataclass

import numpy as np

from simulator import drag_force


@dataclass(frozen=True)
class SensorNoise:
    """Noise levels (one standard deviation), known to the filter."""
    imu: float = 0.05           # [m/s^2]
    radar_floor: float = 0.5    # [m]
    radar_scale: float = 0.002  # fraction of the altitude
    doppler: float = 0.2        # [m/s]

    def sigmas(self, h):
        radar = self.radar_floor + self.radar_scale * abs(h)
        return np.array([self.imu, self.imu, radar, self.doppler, self.doppler])


def read_sensors(state, thrust, planet, vehicle, noise, rng, imu_bias=(0.0, 0.0)):
    """Return [f_x, f_h, altitude, v_x, v_h] with noise."""
    _, h, vx, vh, m = state
    # An accelerometer feels thrust and drag, but NOT gravity
    force = (thrust + drag_force(h, np.array([vx, vh]), planet, vehicle)) / m + imu_bias
    truth = np.array([force[0], force[1], h, vx, vh])
    return truth + noise.sigmas(h) * rng.standard_normal(5)