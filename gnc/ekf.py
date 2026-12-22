"""EKF that estimates the flight state AND the planet. It never sees the truth.

State: [x, h, vx, vh, g, ln(rho0), 1000/H, b_x, b_h, wind]
Using 1/H makes ln(density) = ln(rho0) - h/H linear in the unknowns.
The IMU biases and the wind are optional: with zero prior variance they stay at
zero and the filter reduces to the basic seven-state version.
"""
import numpy as np

from autopilot import PlanetBelief
from vehicle import G0

# What we assume before arrival: only very wide ranges
G_RANGE = (1.0, 18.0)
RHO0_RANGE = (1e-3, 10.0)
H_RANGE = (4_000.0, 20_000.0)
BIAS_SIGMA = 0.05     # IMU bias, one standard deviation [m/s^2]
WIND_SIGMA = 15.0     # horizontal wind, one standard deviation [m/s]
N = 10                # number of states


class PlanetEKF:
    def __init__(self, first_reading, vehicle, noise,
                 estimate_bias=False, estimate_wind=False):
        self.vehicle = vehicle
        self.noise = noise
        self.m = vehicle.mass0
        self.x = np.zeros(N)
        self.P = np.zeros((N, N))
        self.sigma_bias = BIAS_SIGMA * estimate_bias
        self.sigma_wind = WIND_SIGMA * estimate_wind
        self.start(first_reading)
        # Process noise per second: small, so the filter never stops learning
        self.q = np.array([1e-6, 1e-6, 1e-6, 1e-6, 1e-9, 1e-9, 1e-10,
                           1e-10 * estimate_bias, 1e-10 * estimate_bias,
                           1e-6 * estimate_wind])

    def start(self, reading):
        """Build the first estimate from one sensor reading and the wide ranges."""
        sigmas = self.noise.sigmas(reading[2])
        self.x[1:4] = reading[2:5]
        self.P[0, 0] = 1.0   # x is measured from the starting point
        self.P[1:4, 1:4] = np.diag(sigmas[2:5]**2)

        # Uniform distribution on g: mean and variance
        self.x[4] = np.mean(G_RANGE)
        self.P[4, 4] = (G_RANGE[1] - G_RANGE[0])**2 / 12.0

        # Try a grid of atmospheres and weigh each by how well it explains the IMU
        ln_rho0 = np.linspace(*np.log(RHO0_RANGE), 600)
        H = np.linspace(*H_RANGE, 80)   # uniform in H, not in 1/H
        L, HH = np.meshgrid(ln_rho0, H, indexing="ij")
        h, v = reading[2], reading[3:5]
        speed = np.linalg.norm(v)
        drag = 0.5 * np.exp(L - h / HH) * self.vehicle.CdA * speed**2 / self.m
        measured = -reading[:2] @ v / speed   # deceleration along the motion
        # The drag prediction is also uncertain, because h, v and wind are
        sigma_v = np.hypot(self.noise.doppler, self.sigma_wind)
        sigma = np.sqrt(self.noise.imu**2 + self.sigma_bias**2
                        + (2 * drag * sigma_v / speed)**2
                        + (drag * sigmas[2] / HH)**2)
        log_w = -0.5 * ((measured - drag) / sigma)**2 - np.log(sigma)
        w = np.exp(log_w - log_w.max())
        w /= w.sum()
        params = np.stack([L.ravel(), (1000.0 / HH).ravel()])
        mean = params @ w.ravel()
        diff = params - mean[:, None]
        self.x[5:7] = mean
        # The floor covers the grid spacing and the noise on h and v
        self.P[5:7, 5:7] = (w.ravel() * diff) @ diff.T + np.diag([0.05**2, 1e-6])
        self.P[7:9, 7:9] = np.eye(2) * self.sigma_bias**2
        self.P[9, 9] = self.sigma_wind**2

    def drag_acc(self, x, m):
        """Return the drag acceleration and its Jacobian (2xN)."""
        h, v = x[1], x[2:4] - np.array([x[9], 0.0])   # relative to the air
        inv_H = x[6] / 1000.0
        speed = max(np.linalg.norm(v), 1e-6)
        c = 0.5 * np.exp(x[5] - h * inv_H) * self.vehicle.CdA / m
        acc = -c * speed * v
        J = np.zeros((2, N))
        J[:, 1] = -acc * inv_H
        J[:, 2:4] = -c * (speed * np.eye(2) + np.outer(v, v) / speed)
        J[:, 5] = acc
        J[:, 6] = -acc * h / 1000.0
        J[:, 9] = -J[:, 2]
        return acc, J

    def rates(self, x, thrust, m):
        acc = self.drag_acc(x, m)[0] + thrust / m
        return np.array([x[2], x[3], acc[0], acc[1] - x[4],
                         *np.zeros(N - 4)])

    def predict(self, thrust, dt):
        """Move the estimate forward, using the thrust that was commanded."""
        m_new = self.m - np.linalg.norm(thrust) / (self.vehicle.isp * G0) * dt
        m_mid = 0.5 * (self.m + m_new)

        # Jacobian of the motion, second order in dt
        A = np.zeros((N, N))
        A[0, 2] = A[1, 3] = 1.0
        A[2:4] = self.drag_acc(self.x, self.m)[1]
        A[3, 4] = -1.0
        F = np.eye(N) + A * dt + A @ A * dt**2 / 2.0

        k1 = self.rates(self.x, thrust, self.m)
        k2 = self.rates(self.x + 0.5 * dt * k1, thrust, m_mid)
        k3 = self.rates(self.x + 0.5 * dt * k2, thrust, m_mid)
        k4 = self.rates(self.x + dt * k3, thrust, m_new)
        self.x = self.x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        self.P = F @ self.P @ F.T + np.diag(self.q * dt)
        self.m = m_new
        
    def update(self, reading, thrust):
        """Correct the estimate with one sensor reading."""
        acc, J = self.drag_acc(self.x, self.m)
        predicted = np.concatenate([acc + thrust / self.m + self.x[7:9], self.x[1:4]])
        C = np.zeros((5, N))
        C[:2] = J                  # the IMU sees the atmosphere
        C[:2, 7:9] = np.eye(2)     # and its own biases
        C[2:, 1:4] = np.eye(3)     # radar and Doppler see h, vx, vh
        R = np.diag(self.noise.sigmas(self.x[1])**2)
        S = C @ self.P @ C.T + R
        K = np.linalg.solve(S, C @ self.P).T
        self.x = self.x + K @ (reading - predicted)
        I_KC = np.eye(N) - K @ C
        self.P = I_KC @ self.P @ I_KC.T + K @ R @ K.T   # Joseph form

    def belief(self):
        """The planet as currently understood, ready for the autopilot."""
        inv_H = max(self.x[6], 1e-3)   # early noise could make it negative
        return PlanetBelief(self.x[4], np.exp(self.x[5]), 1000.0 / inv_H,
                            np.sqrt(self.P[4, 4]), self.x[9])