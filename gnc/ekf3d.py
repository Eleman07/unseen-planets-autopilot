"""EKF for the 3D vehicle. It never sees the truth.

State: position (3), velocity (3), g, ln(rho0), 1000/H, IMU bias (3), wind (2),
terrain height under the vehicle, thrust scale error. Heights are measured from
the ground below the starting point.
"""
import numpy as np

from autopilot import PlanetBelief
from ekf import G_RANGE, H_RANGE, RHO0_RANGE
from vehicle import G0

P, V = slice(0, 3), slice(3, 6)
G, L, S = 6, 7, 8
B, W = slice(9, 12), slice(12, 14)
T, K = 14, 15
N = 16
NOISE_MARGIN = 1.3   # the real noise level is not known exactly


class PlanetEKF3D:
    def __init__(self, reading, vehicle, noise):
        self.vehicle, self.noise = vehicle, noise
        self.m = vehicle.mass0
        self.thrust = 0.0            # modeled engine output [N]
        self.axis = reading["axis"]
        self.rejected = [0, 0]       # consecutive radar and Doppler rejections
        # Process noise per second. The atmosphere terms are larger than in the
        # first version because the real profile is not exactly exponential.
        self.q = np.array([1e-4] * 3 + [1e-3] * 3 + [1e-8, 1e-4, 1e-6]
                          + [1e-8] * 3 + [1.0] * 2 + [0.01, 1e-8])
        self.start(reading)

    def start(self, reading):
        x, cov = np.zeros(N), np.zeros(N)
        h, v = reading["radar"], reading["velocity"]
        radar = self.noise.radar(h)
        x[2], x[V], x[G] = h, v, np.mean(G_RANGE)
        cov[P] = [1.0, 1.0, radar**2]
        cov[V] = self.noise.doppler**2
        cov[G] = (G_RANGE[1] - G_RANGE[0])**2 / 12.0
        cov[B], cov[W], cov[T], cov[K] = 0.05**2, 10.0**2, 1.0, 0.02**2
        self.x, self.P = x, np.diag(cov)

        # Weigh a grid of atmospheres by how well each explains the first reading
        ln_rho0 = np.linspace(*np.log(RHO0_RANGE), 600)
        LL, HH = np.meshgrid(ln_rho0, np.linspace(*H_RANGE, 80), indexing="ij")
        speed = np.linalg.norm(v)
        drag = 0.5 * np.exp(LL - h / HH) * self.vehicle.CdA * speed**2 / self.m
        measured = -reading["force"] @ v / speed
        sigma = np.sqrt(self.noise.imu**2 + 0.05**2 + (2 * drag * 10.0 / speed)**2
                        + (drag * radar / HH)**2)
        log_w = -0.5 * ((measured - drag) / sigma)**2 - np.log(sigma)
        w = np.exp(log_w - log_w.max()).ravel()
        w /= w.sum()
        params = np.stack([LL.ravel(), (1000.0 / HH).ravel()])
        x[L:S + 1] = params @ w
        diff = params - x[L:S + 1, None]
        self.P[L:S + 1, L:S + 1] = (w * diff) @ diff.T + np.diag([0.05**2, 1e-6])

    def drag_acc(self, x, m):
        """Drag acceleration and its Jacobian."""
        air = x[V].copy()
        air[:2] -= x[W]
        speed = max(np.sqrt(air @ air), 1e-6)
        inv_H = x[S] / 1000.0
        c = 0.5 * np.exp(min(x[L] - x[2] * inv_H, 10.0)) * self.vehicle.CdA / m
        acc = -c * speed * air
        J = np.zeros((3, N))
        J[:, 2] = -acc * inv_H
        J[:, V] = -c * (speed * np.eye(3) + np.outer(air, air) / speed)
        J[:, L] = acc
        J[:, S] = -acc * x[2] / 1000.0
        J[:, W] = -J[:, 3:5]
        return acc, J

    def predict(self, command, axis, dt):
        """Propagate with the commanded thrust, the engine lag and the attitude."""
        decay = np.exp(-dt / self.vehicle.engine_lag)
        end = command + (self.thrust - command) * decay
        mean = command + (self.thrust - command) * (1 - decay) * self.vehicle.engine_lag / dt
        push = 0.5 * (self.axis + axis) * mean
        m_new = self.m - mean / (self.vehicle.isp * G0) * dt
        m_mid = 0.5 * (self.m + m_new)

        x = self.x
        drag, J = self.drag_acc(x, m_mid)
        A = np.zeros((N, N))
        A[0, 3] = A[1, 4] = A[2, 5] = 1.0
        A[V] = J
        A[5, G] = -1.0
        A[V, K] = push / m_mid
        F = np.eye(N) + A * dt + A @ A * dt**2 / 2.0

        def acceleration(y):
            a = self.drag_acc(y, m_mid)[0] + (1 + x[K]) * push / m_mid
            a[2] -= x[G]
            return a
        half = x.copy()                       # midpoint rule for the drag
        half[V] += 0.5 * dt * acceleration(x)
        half[P] += 0.5 * dt * x[V]
        a = acceleration(half)
        new = x.copy()
        new[P] += dt * half[V]
        new[V] += dt * a
        q = self.q * dt
        q[T] += 1.0 * np.hypot(x[3], x[4]) * dt     # terrain changes as we move
        self.x, self.P = new, F @ self.P @ F.T + np.diag(q)
        self.m, self.thrust, self.axis = m_new, end, axis

    def update(self, reading):
        x = self.x
        drag, J = self.drag_acc(x, self.m)
        push = self.thrust * self.axis / self.m
        height = x[2] - x[T]
        z = np.concatenate([reading["force"], [reading["radar"]], reading["velocity"]])
        expected = np.concatenate([drag + (1 + x[K]) * push + x[B], [height], x[V]])
        C = np.zeros((7, N))
        C[:3] = J
        C[:3, B] = np.eye(3)
        C[:3, K] = push
        C[3, 2], C[3, T] = 1.0, -1.0
        C[4:, V] = np.eye(3)
        imu = self.noise.imu**2 + (self.noise.attitude * self.thrust / self.m)**2
        R = np.array([imu] * 3 + [self.noise.radar(height)**2] + [self.noise.doppler**2] * 3)
        R *= NOISE_MARGIN**2

        # Skip missing readings and reject wild ones (but not forever)
        use = ~np.isnan(z)
        error = np.where(use, z - expected, 0.0)
        spread = np.sqrt(np.einsum("ij,jk,ik->i", C, self.P, C) + R)
        for i, rows in enumerate((slice(3, 4), slice(4, 7))):
            if use[rows].all():
                wild = np.any(np.abs(error[rows]) > 6 * spread[rows]) and self.rejected[i] < 10
                self.rejected[i] = self.rejected[i] + 1 if wild else 0
                use[rows] = not wild
        C, R, error = C[use], np.diag(R[use]), error[use]
        gain = np.linalg.solve(C @ self.P @ C.T + R, C @ self.P).T
        self.x = x + gain @ error
        I_KC = np.eye(N) - gain @ C
        self.P = I_KC @ self.P @ I_KC.T + gain @ R @ gain.T

    @property
    def height(self):
        """Height above the ground below the vehicle."""
        return self.x[2] - self.x[T]

    def belief(self):
        return PlanetBelief(self.x[G], np.exp(self.x[L]), 1000.0 / max(self.x[S], 1e-3),
                            np.sqrt(self.P[G, G]), self.x[W].copy())
