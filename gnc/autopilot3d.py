"""Guidance, control and landing forecast for the 3D vehicle.

This module never reads the true world: it receives estimates and a belief.
"""
import math

import numpy as np
from scipy.linalg import expm, solve_discrete_are

from autopilot import Guidance
from vehicle import G0


def solve_lqr(A, B, Q, R):
    P = solve_discrete_are(A, B, Q, R)
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)[0]


def velocity_lqr(dt, lag, max_integral, max_error, max_acc):
    """LQR that knows the actuator is late. State: [integral of e, e, acceleration]."""
    M = np.zeros((4, 4))
    M[0, 1] = M[1, 2] = 1.0
    M[2, 2], M[2, 3] = -1.0 / lag, 1.0 / lag
    D = expm(M * dt)
    A, B = D[:3, :3], D[:3, 3:]
    Q = np.diag([1 / max_integral**2, 1 / max_error**2, 0.0])
    return solve_lqr(A, B, Q, np.array([[1 / max_acc**2]])), A, B


def attitude_lqr(dt, max_angle=0.08, max_rate=0.25, max_acc=0.4):
    """LQR on [angle, rate] for one tilt axis, per unit of inertia."""
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * dt**2], [dt]])
    Q = np.diag([1 / max_angle**2, 1 / max_rate**2])
    return solve_lqr(A, B, Q, np.array([[1 / max_acc**2]])), A, B


class Autopilot3D:
    SCAN_HEIGHT = 500.0       # when to look for a flat spot [m]
    HOLD_HEIGHT = 12.0        # below this only stop, do not chase the spot [m]
    FLARE_HEIGHT = 3.0        # below this stay almost upright [m]
    FLARE_TILT = 12.0         # [deg]
    FUEL_MARGIN = 100.0       # forecast reserve below which we warn [kg]
    ATTITUDE_LAG = 0.8        # tilt response assumed by the lateral LQR [s]

    def __init__(self, vehicle, dt):
        self.vehicle, self.dt = vehicle, dt
        self.guidance = Guidance(vehicle, eta=0.75)
        self.Kv = velocity_lqr(dt, vehicle.engine_lag, 2.0, 1.0, 2.0)[0]
        self.Kh = velocity_lqr(dt, self.ATTITUDE_LAG, 3.0, 1.0, 1.0)[0]
        self.Ka = attitude_lqr(dt)[0]
        self.integral = np.zeros(3)
        self.engine_on = False
        self.target = None

    def wants_scan(self, height):
        return self.target is None and self.engine_on and height < self.SCAN_HEIGHT

    def scan_area(self, height, v):
        """Where to look: center (relative to the vehicle) and radius.

        The center is where the vehicle would stop by itself while braking.
        """
        time_left = 2.0 * height / max(-v[2], 1.0)
        return v[:2] * time_left / 3.0, float(np.clip(0.4 * time_left**2, 10.0, 80.0))

    def choose_target(self, position, offsets, slopes, center):
        """Pick a flat place, close to where the vehicle is going anyway."""
        cost = np.degrees(slopes) + 0.05 * np.hypot(*(offsets - center).T)
        self.target = position[:2] + offsets[np.argmin(cost)]

    def lateral_reference(self, position, height, v):
        if self.target is None or height < self.HOLD_HEIGHT:
            return np.zeros(2)
        wanted = 0.4 * (self.target - position[:2])
        time_left = 2.0 * (height - self.HOLD_HEIGHT) / max(-v[2], 1.0)
        limit = min(12.0, 1.0 * time_left)       # always slow enough to stop
        return wanted * min(1.0, limit / max(math.hypot(*wanted), 1e-9))

    def vertical_reference(self, height, v, m, belief):
        """Braking profile, slowed down if the sideways motion needs more time."""
        v_ref, a_ref, _ = self.guidance.reference(height, v[2], m, belief)
        push = self.vehicle.max_thrust / m
        side_acc = 0.25 * (belief.g + self.guidance.eta * max(push - belief.g, 0.0))
        time_needed = 1.5 * math.hypot(v[0], v[1]) / side_acc
        above = max(height - self.guidance.h_final, 0.0)
        slow = -(self.guidance.v_touchdown + above / max(time_needed, 1e-3))
        if above > 0.0 and slow > v_ref:
            return slow, -v[2] / time_needed
        return v_ref, a_ref

    def command(self, position, height, v, m, thrust, axis, omega, body, belief):
        """Return (thrust command, torque). 'body' has the body x, y axes as columns."""
        v_ref, a_ref = self.vertical_reference(height, v, m, belief)
        if not self.engine_on and v[2] <= v_ref:
            self.engine_on = True

        air = v.copy()
        air[:2] -= belief.wind
        rho = belief.rho0 * math.exp(min(-position[2] / belief.H, 50.0))
        drag = -0.5 * rho * self.vehicle.CdA * math.sqrt(air @ air) * air
        if not self.engine_on:
            return 0.0, self.point(np.array([0.0, 0.0, 1.0]), axis, omega, body, m)

        reference = np.append(self.lateral_reference(position, height, v), v_ref)
        forward = np.array([0.0, 0.0, a_ref])
        error = v - reference
        gravity = np.array([0.0, 0.0, belief.g])
        now = (thrust * axis + drag) / m - gravity - forward
        gains = np.array([self.Kh, self.Kh, self.Kv])
        acc = forward - (gains[:, 0] * self.integral + gains[:, 1] * error + gains[:, 2] * now)
        wanted = m * (acc + gravity) - drag

        # Limits: vertical axis first, then the sideways part that is left
        t_max = self.vehicle.max_thrust
        up = min(max(wanted[2], 0.0), t_max)
        if up <= 0.0:                         # braking too early: coast again
            self.engine_on = False
            self.integral[:] = 0.0
            return 0.0, self.point(np.array([0.0, 0.0, 1.0]), axis, omega, body, m)
        side = math.hypot(wanted[0], wanted[1])
        tilt = self.FLARE_TILT if height < self.FLARE_HEIGHT else self.vehicle.max_tilt_deg
        side_max = min(up * math.tan(math.radians(tilt)),
                       math.sqrt(max(t_max**2 - up**2, 0.0)))
        shrink = min(1.0, side_max / max(side, 1e-9))
        force = np.array([wanted[0] * shrink, wanted[1] * shrink, up])
        if shrink == 1.0:
            self.integral[:2] += error[:2] * self.dt
        if up == wanted[2]:
            self.integral[2] += error[2] * self.dt
        size = math.sqrt(force @ force)
        # Keep the vertical force right while the body is still turning
        throttle = min(up / max(axis[2], 0.5), t_max)
        return throttle, self.point(force / size, axis, omega, body, m)

    def point(self, direction, axis, omega, body, m):
        """Attitude LQR: turn the thrust axis towards 'direction', stop the roll."""
        turn = body.T @ np.cross(axis, direction)
        inertia = self.vehicle.inertia(m)
        torque = np.array([
            inertia[0] * (self.Ka[0] * turn[0] - self.Ka[1] * omega[0]),
            inertia[1] * (self.Ka[0] * turn[1] - self.Ka[1] * omega[1]),
            -inertia[2] * omega[2]])
        limit = self.vehicle.max_torque
        return np.clip(torque, -limit, limit)

    def forecast(self, z, height, v, m, belief, dt=0.1):
        """Fly the rest of the descent in the believed world.

        Returns (fuel left, vertical speed at contact). A plain vertical model:
        coast, then follow the braking profile within the thrust limit.
        """
        t_max, CdA = self.vehicle.max_thrust, self.vehicle.CdA
        dry, eta = self.vehicle.dry_mass, self.guidance.eta
        flow = 1.0 / (self.vehicle.isp * G0)
        g = belief.g + belief.sigma_g
        side = math.hypot(v[0] - belief.wind[0], v[1] - belief.wind[1])
        ground = z - height
        vz, burning = v[2], self.engine_on
        h_final, v_td = self.guidance.h_final, self.guidance.v_touchdown
        for _ in range(20_000):
            if height <= 0.0:
                break
            a_brake = max(eta * (t_max / m - g), 0.1)
            v_ref = -math.sqrt(v_td**2 + 2 * a_brake * max(height - h_final, 0.0))
            speed = math.hypot(vz, side)
            c = 0.5 * belief.rho0 * math.exp(min(-(ground + height) / belief.H, 50.0)) * CdA / m
            drag = -c * speed * vz
            thrust = 0.0
            burning = burning or vz <= v_ref
            if burning and m > dry:
                a_ref = a_brake * vz / v_ref if height > h_final else 0.0
                thrust = min(max(m * (a_ref + 2.0 * (v_ref - vz) + g - drag), 0.0), t_max)
                burning = thrust > 0.0
            vz += (thrust / m + drag - g) * dt
            side -= c * speed * side * dt + (0.1 * side * dt if burning else 0.0)
            height += vz * dt
            m -= thrust * flow * dt
        return m - dry, vz
