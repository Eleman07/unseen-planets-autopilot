"""High-fidelity truth: rigid body in 3D, terrain, gusts and imperfect models.

Everything here belongs to the simulator. The flight software never reads it.
Frame: x and y horizontal, z up. State vector of the vehicle:
[r (3), v (3), q (4, body to inertial), omega (3, body), mass, thrust]
"""
from dataclasses import dataclass

import numpy as np

from vehicle import G0, Vehicle

DT = 0.05
GUST_TIME = 4.0            # correlation time of the gusts [s]


@dataclass(frozen=True)
class RigidVehicle(Vehicle):
    """The vehicle of the first version, with size, engine lag and attitude jets."""
    height: float = 11.0           # [m]
    radius: float = 2.35           # [m]
    engine_lag: float = 0.2        # first-order time constant [s]
    max_torque: float = 60_000.0   # attitude jets, per axis [N m]
    cp_offset: float = 0.2         # center of pressure above center of mass [m]

    def inertia(self, m):
        side = m * (3 * self.radius**2 + self.height**2) / 12.0
        return np.array([side, side, 0.5 * m * self.radius**2])


@dataclass(frozen=True)
class World:
    g: float
    rho0: float
    H: float                       # scale height at the reference level [m]
    lapse: float = 0.0             # relative change of H over 10 km
    ripple: tuple = (0.0, 3000.0, 0.0)   # density waves: amplitude, length, phase
    wind: tuple = (0.0, 0.0)       # wind far above the ground [m/s]
    gust: float = 0.0              # gust standard deviation [m/s]
    terrain: np.ndarray = None     # rows of [kx, ky, phase, amplitude]
    cda_scale: float = 1.0         # true value / value known by the pilot
    thrust_scale: float = 1.0
    noise_scale: float = 1.0
    imu_bias: tuple = (0.0, 0.0, 0.0)
    sensor_faults: bool = True     # missing and wild radar and Doppler readings

    def density(self, z):
        if abs(self.lapse) < 1e-9:
            column = z / self.H
        else:                      # scale height varying linearly with altitude
            a = self.lapse / 10_000.0
            column = np.log(max(1.0 + a * z, 1e-3)) / (a * self.H)
        amplitude, length, phase = self.ripple
        return self.rho0 * np.exp(-column + amplitude * np.sin(2 * np.pi * z / length + phase))

    def ground(self, x, y):
        """Terrain height; x and y may be arrays."""
        if self.terrain is None:
            return 0.0 * x
        kx, ky, phase, amplitude = self.terrain.T
        return np.sin(np.multiply.outer(x, kx) + np.multiply.outer(y, ky) + phase) @ amplitude

    def slope(self, x, y):
        """Steepness as an angle in radians."""
        if self.terrain is None:
            return 0.0 * x
        kx, ky, phase, amplitude = self.terrain.T
        c = np.cos(np.multiply.outer(x, kx) + np.multiply.outer(y, ky) + phase) * amplitude
        return np.arctan(np.hypot(c @ kx, c @ ky))

    def wind_at(self, height, gust):
        """Boundary layer: the mean wind weakens near the ground, gusts remain."""
        profile = 0.4 + 0.6 * min(max(height, 0.0) / 500.0, 1.0)
        return np.array([self.wind[0] * profile + gust[0], self.wind[1] * profile + gust[1], 0.0])


def rotation(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                     a[0] * b[1] - a[1] * b[0]])


def drag_force(z, v, wind, world, vehicle):
    air = v - wind
    return (-0.5 * world.density(z) * vehicle.CdA * world.cda_scale
            * np.sqrt(air @ air) * air)


def derivative(s, thrust_command, torque, wind, world, vehicle):
    v, q, omega, m, thrust = s[3:6], s[6:10], s[10:13], s[13], s[14]
    R = rotation(q)
    drag = drag_force(s[2], v, wind, world, vehicle)
    acc = (world.thrust_scale * thrust * R[:, 2] + drag) / m
    acc[2] -= world.g

    inertia = vehicle.inertia(m)
    aero = R.T @ cross(vehicle.cp_offset * R[:, 2], drag)
    air = v - wind
    damping = (0.25 * world.density(s[2]) * np.sqrt(air @ air) * vehicle.CdA
               * (vehicle.height / 2)**2)
    omega_dot = (torque + aero - damping * omega - cross(omega, inertia * omega)) / inertia
    w, x, y, z = q
    a, b, c = omega
    q_dot = 0.5 * np.array([-x * a - y * b - z * c, w * a + y * c - z * b,
                            w * b - x * c + z * a, w * c + x * b - y * a])
    return np.concatenate([v, acc, q_dot, omega_dot,
                           [-thrust / (vehicle.isp * G0),
                            (thrust_command - thrust) / vehicle.engine_lag]])


def step(s, thrust_command, torque, wind, world, vehicle, dt=DT):
    args = (thrust_command, torque, wind, world, vehicle)
    k1 = derivative(s, *args)
    k2 = derivative(s + 0.5 * dt * k1, *args)
    k3 = derivative(s + 0.5 * dt * k2, *args)
    k4 = derivative(s + dt * k3, *args)
    new = s + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    new[6:10] /= np.sqrt(new[6:10] @ new[6:10])
    return new


def random_terrain(rng, rms_slope):
    """Sum of waves from 60 m to about 4 km long with the requested RMS slope."""
    length = 60.0 * 1.6 ** np.arange(10)
    heading = rng.uniform(0, 2 * np.pi, 10)
    slope = length ** -0.2
    slope *= np.tan(rms_slope) / np.sqrt(np.sum(slope**2) / 2)
    k = 2 * np.pi / length
    return np.column_stack([k * np.cos(heading), k * np.sin(heading),
                            rng.uniform(0, 2 * np.pi, 10), slope / k])


def random_world(rng, g_range=(1.0, 18.0), max_wind=20.0):
    speed, heading = rng.uniform(0, max_wind), rng.uniform(0, 2 * np.pi)
    return World(
        g=rng.uniform(*g_range), rho0=10.0 ** rng.uniform(-3, 1), H=rng.uniform(4e3, 2e4),
        lapse=rng.uniform(-0.25, 0.25),
        ripple=(rng.uniform(0, 0.05), rng.uniform(2e3, 5e3), rng.uniform(0, 2 * np.pi)),
        wind=(speed * np.cos(heading), speed * np.sin(heading)), gust=rng.uniform(0, 2.0),
        terrain=random_terrain(rng, np.radians(rng.uniform(1.0, 7.0))),
        cda_scale=rng.uniform(0.9, 1.1), thrust_scale=1 + 0.01 * rng.standard_normal(),
        noise_scale=rng.uniform(0.7, 1.4), imu_bias=tuple(0.05 * rng.standard_normal(3)))


def random_arrival(rng, world, vehicle):
    """Entry conditions are also different on every flight."""
    heading, side = rng.uniform(0, 2 * np.pi), rng.uniform(0, 80)
    tilt = np.radians(rng.normal(0, 3, 2))
    q = np.array([1.0, tilt[0] / 2, tilt[1] / 2, 0.0])
    z = world.ground(0.0, 0.0) + rng.uniform(8_000, 12_000)
    return np.concatenate([[0, 0, z, side * np.cos(heading), side * np.sin(heading),
                            -rng.uniform(150, 250)], q / np.linalg.norm(q), np.zeros(3),
                           [vehicle.mass0, 0.0]])


# ---------- sensors ----------
@dataclass(frozen=True)
class SensorNoise3D:
    """What the pilot BELIEVES about its sensors (one standard deviation)."""
    imu: float = 0.05
    radar_floor: float = 0.5
    radar_scale: float = 0.002
    doppler: float = 0.2
    attitude: float = 0.001        # star tracker and gyros [rad]

    def radar(self, height):
        return self.radar_floor + self.radar_scale * abs(height)


def read_sensors(s, wind, world, vehicle, noise, rng, perfect_link=False):
    """Return a dict: 'force', 'axis', 'omega', 'radar', 'velocity'.

    Radar and Doppler sometimes miss a reading (NaN) or return a wild one.
    """
    k = world.noise_scale
    R = rotation(s[6:10])
    drag = drag_force(s[2], s[3:6], wind, world, vehicle)
    force = (world.thrust_scale * s[14] * R[:, 2] + drag) / s[13]
    height = s[2] - world.ground(s[0], s[1])
    axis = R[:, 2] + k * noise.attitude * rng.standard_normal(3)
    radar = height + k * noise.radar(height) * rng.standard_normal()
    velocity = s[3:6] + k * noise.doppler * rng.standard_normal(3)
    luck = rng.random(2)
    wild = rng.standard_normal(4)
    if world.sensor_faults and not perfect_link:
        if luck[0] < 0.05:
            radar = np.nan
        elif luck[0] < 0.06:
            radar *= 1 + 0.3 * wild[0]
        if luck[1] < 0.05:
            velocity = np.full(3, np.nan)
        elif luck[1] < 0.06:
            velocity = velocity + 20 * wild[1:]
    return {"force": force + world.imu_bias + k * noise.imu * rng.standard_normal(3),
            "axis": axis / np.linalg.norm(axis), "omega": s[10:13].copy(),
            "radar": radar, "velocity": velocity}


def scan_terrain(s, world, center, reach, rng=None):
    """Lidar map of a disk on the ground: offsets from the vehicle and slopes."""
    n = np.arange(-reach, reach + 1e-9, 5.0)
    dx, dy = (a.ravel() for a in np.meshgrid(n, n))
    near = np.hypot(dx, dy) <= reach + 1e-9
    dx, dy = dx[near] + center[0], dy[near] + center[1]
    slope = world.slope(s[0] + dx, s[1] + dy)
    if rng is not None:
        slope = np.abs(slope + np.radians(1.0) * rng.standard_normal(len(slope)))
    return np.column_stack([dx, dy]), slope


def landing_report(s, world, vehicle):
    """Judge the state at contact. Every condition must hold."""
    tilt = np.arccos(np.clip(rotation(s[6:10])[2, 2], -1, 1))
    checks = {
        "vertical speed": abs(s[5]) <= 2.0,
        "horizontal speed": np.hypot(s[3], s[4]) <= 1.0,
        "propellant": s[13] > vehicle.dry_mass,
        "tilt": tilt <= np.radians(15.0),
        "slope": world.slope(s[0], s[1]) <= np.radians(12.0),
    }
    return all(checks.values()), [k for k, ok in checks.items() if not ok]
