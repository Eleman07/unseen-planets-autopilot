"""Guidance and LQR control. This module never sees the true Planet."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are


@dataclass
class PlanetBelief:
    """What the autopilot THINKS the planet is (from the oracle or the EKF)."""
    g: float
    rho0: float
    H: float
    sigma_g: float = 0.0   # uncertainty on g, one standard deviation
    wind: float = 0.0      # horizontal wind [m/s]


class Guidance:
    """Coast with the engine off, then brake along an altitude-based profile."""

    def __init__(self, vehicle, eta=0.8, k_sigma=3.0, v_touchdown=1.0, h_final=5.0):
        self.vehicle = vehicle
        self.eta = eta                  # fraction of the available braking used
        self.k_sigma = k_sigma          # caution against uncertainty on g
        self.v_touchdown = v_touchdown  # final descent speed [m/s]
        self.h_final = h_final          # constant-speed below this altitude [m]

    def reference(self, h, vh, m, belief):
        """Return (reference velocity, feedforward acceleration, guaranteed)."""
        g_safe = belief.g + self.k_sigma * belief.sigma_g
        a_brake = self.eta * (self.vehicle.max_thrust / m - g_safe)
        guaranteed = a_brake > 0.0
        a_brake = max(a_brake, 0.1)
        h_brake = max(h - self.h_final, 0.0)
        v_ref = -np.sqrt(self.v_touchdown**2 + 2.0 * a_brake * h_brake)
        # Chain rule: dv_ref/dt = (dv_ref/dh) * vh
        a_ref = a_brake * vh / v_ref if h_brake > 0.0 else 0.0
        return v_ref, a_ref, guaranteed 
    

def design_lqr(dt, max_integral=2.0, max_error=1.0, max_acc=2.0):
    """Discrete LQR for one axis. Error state: [integral of e_v, e_v]."""
    A = np.array([[1.0, dt], [0.0, 1.0]])
    B = np.array([[0.5 * dt**2], [dt]])
    # Bryson's rule: weight = 1 / (largest acceptable value)^2
    Q = np.diag([1.0 / max_integral**2, 1.0 / max_error**2])
    R = np.array([[1.0 / max_acc**2]])
    P = solve_discrete_are(A, B, Q, R)
    K = np.linalg.solve(B.T @ P @ B + R, B.T @ P @ A)
    return K[0], A, B

class Autopilot:
    def __init__(self, vehicle, dt=0.05):
        self.vehicle = vehicle
        self.dt = dt
        self.guidance = Guidance(vehicle)
        self.K, _, _ = design_lqr(dt)
        self.integral = np.zeros(2)
        self.engine_on = False
        self.guaranteed = True

    def command(self, state, belief):
        """Return the thrust vector [Tx, Th] in newtons."""
        _, h, vx, vh, m = state
        v = np.array([vx, vh])
        v_ref, a_ref, self.guaranteed = self.guidance.reference(h, vh, m, belief)
        # Coast until the descent becomes as fast as the braking profile allows
        if not self.engine_on:
            if vh > v_ref:
                return np.zeros(2)
            self.engine_on = True

        # LQR feedback plus guidance feedforward
        error = v - np.array([0.0, v_ref])
        acc = np.array([0.0, a_ref]) - self.K[0] * self.integral - self.K[1] * error
        
        # Cancel the believed gravity and drag
        rho = belief.rho0 * np.exp(-h / belief.H)
        air = v - np.array([belief.wind, 0.0])
        drag = -0.5 * rho * self.vehicle.CdA * np.linalg.norm(air) * air
        wanted = m * (acc + np.array([0.0, belief.g])) - drag
        thrust = self.limit(wanted)

        # Braking started too early (g was still uncertain): go back to coasting
        if thrust[1] <= 0.0:
            self.engine_on = False
            self.integral[:] = 0.0
            return np.zeros(2)
        # Anti-windup: integrate only the axes that are not saturated
        free = np.isclose(thrust, wanted)
        self.integral[free] += error[free] * self.dt
        return thrust

    def limit(self, wanted):
        """Apply thrust and tilt limits, giving priority to the vertical axis."""
        t_max = self.vehicle.max_thrust
        th = np.clip(wanted[1], 0.0, t_max)
        tx_max = min(th * np.tan(np.radians(self.vehicle.max_tilt_deg)),
                     np.sqrt(t_max**2 - th**2))
        return np.array([np.clip(wanted[0], -tx_max, tx_max), th])