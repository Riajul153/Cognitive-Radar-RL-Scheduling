"""Classical monopulse + Kalman-filter angle tracker (direction-cosine space).

A competent, fair classical baseline for the cognitive beam-tracking task. It
consumes exactly the same 10-D observation as the learned agent (no privileged
information) and emits the same 2-D parametric action.

Design notes
------------
The monopulse difference beams of this UPA sense errors in *direction-cosine*
coordinates, not (theta, phi):

    u = sin(theta) cos(phi)   (x-axis / elevation-difference beam)
    v = sin(theta) sin(phi)   (y-axis / azimuth-difference beam)

and the calibrated discriminant is linear with slope s ~= 0.87:

    err_el ~= s * (u_target - u_beam),   err_az ~= s * (v_target - v_beam).

Tracking is therefore done with a constant-velocity Kalman filter on the state
[u, u_dot, v, v_dot], which is globally non-singular (unlike a (theta, phi)
filter, which is ill-conditioned near boresight). When the target fades (low
received power, e.g. the array is mispointed or the element pattern attenuates
the return), the angle discriminant is unreliable, so the measurement-noise
covariance is inflated and the filter coasts open-loop on its prior — the
classical analogue of the learned outage mask.
"""
from __future__ import annotations

import numpy as np


class UVEKFTracker:
    def __init__(
        self,
        hpbw_rad: float,
        max_angular_step_rad: float,
        dt: float = 0.01,
        mono_slope: float = 0.87,
        q_accel: float = 4.0,
        meas_noise_dircos: float = 0.012,
        coast_power: float = 0.15,
        elevation_max_rad: float = np.radians(60.0),
    ) -> None:
        self.hpbw = hpbw_rad
        self.max_step = max_angular_step_rad
        self.dt = dt
        self.s = mono_slope
        self.coast_power = coast_power
        self.el_max = elevation_max_rad

        # State: [u, u_dot, v, v_dot]
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64)

        self.F = np.array([
            [1.0, dt, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, dt],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # Process noise from a white-acceleration model (per axis)
        q = q_accel
        qpos = (dt**4) / 4.0 * q
        qcov = (dt**3) / 2.0 * q
        qvel = (dt**2) * q
        self.Q = np.array([
            [qpos, qcov, 0.0, 0.0],
            [qcov, qvel, 0.0, 0.0],
            [0.0, 0.0, qpos, qcov],
            [0.0, 0.0, qcov, qvel],
        ], dtype=np.float64)

        self.H = np.array([[1.0, 0.0, 0.0, 0.0],
                           [0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
        self.r_nom = float(meas_noise_dircos) ** 2
        self._initialized = False

    def reset(self) -> None:
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64)
        self._initialized = False

    @staticmethod
    def _beam_uv(b_theta: float, b_phi: float) -> tuple[float, float]:
        return (np.sin(b_theta) * np.cos(b_phi),
                np.sin(b_theta) * np.sin(b_phi))

    def act(self, obs: np.ndarray) -> np.ndarray:
        # ── Decode the (shared, non-privileged) observation ──────────────
        err_el = obs[0] * self.hpbw
        err_az = obs[1] * self.hpbw
        power = (obs[2] + 1.0) / 2.0
        b_theta = (obs[4] + 1.0) * (np.pi / 4.0)
        b_phi = obs[5] * np.pi

        u_b, v_b = self._beam_uv(b_theta, b_phi)

        # Monopulse measurement in direction-cosine space
        u_meas = u_b + err_el / self.s
        v_meas = v_b + err_az / self.s
        z = np.array([u_meas, v_meas], dtype=np.float64)

        # Initialize the filter onto the first measurement
        if not self._initialized:
            self.x = np.array([u_meas, 0.0, v_meas, 0.0], dtype=np.float64)
            self.P = np.diag([self.r_nom, 1.0, self.r_nom, 1.0])
            self._initialized = True

        # ── Adaptive measurement noise (coast through fades) ─────────────
        if power < self.coast_power:
            R = np.eye(2) * 1e6
        else:
            R = np.eye(2) * (self.r_nom / max(power, 1e-3) ** 2)

        # ── EKF predict / update ─────────────────────────────────────────
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q
        y = z - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        self.x = x_pred + K @ y
        self.P = (np.eye(4) - K @ self.H) @ P_pred

        # ── Controller: aim where the target will be next step ───────────
        x_next = self.F @ self.x
        u_des, v_des = x_next[0], x_next[2]
        rho = np.hypot(u_des, v_des)
        if rho > 0.999:                      # keep inside the visible disk
            u_des, v_des = u_des / rho * 0.999, v_des / rho * 0.999
            rho = 0.999
        theta_des = np.arcsin(rho)
        phi_des = np.arctan2(v_des, u_des)

        d_theta = theta_des - b_theta
        d_phi = (phi_des - b_phi + np.pi) % (2.0 * np.pi) - np.pi

        a0 = np.clip(d_theta / self.max_step, -1.0, 1.0)
        a1 = np.clip(d_phi / self.max_step, -1.0, 1.0)
        return np.array([a0, a1], dtype=np.float32)
