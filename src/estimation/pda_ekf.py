"""PDA tracker for the complex range-Doppler-angle scenario.

State is carried in direction-cosine / range coordinates

    x = [u, udot, v, vdot, R, Rdot],

so the angular rates (udot, vdot) -- which govern how a coasting track drifts in
ANGLE between looks -- are first-class state estimated *directly* from the (u,v)
measurements. This is the coordinate the proven angle-only UV-Kalman uses, and it
coasts far better than a Cartesian filter (whose cross-range velocity is only
weakly observable from intermittent angle looks). Range R and range-rate Rdot
(Doppler) are tracked alongside for the radar-equation SNR and the range gate.

Because the measurement z = [R, Rdot, u, v] is a LINEAR function of this state, the
update is an exact Kalman update (no EKF linearisation). Clutter and missed
detections are handled by parametric Probabilistic Data Association (Bar-Shalom):
each look yields the true detection (with probability P_d) plus a Poisson number of
false detections, and the filter forms a probabilistically-weighted combined update.
"""
from __future__ import annotations

import numpy as np

GATE_PROB = 0.99
_M = 4

# measurement matrix z = [R, Rdot, u, v] = H x  (state [u,udot,v,vdot,R,Rdot])
_H = np.array([
    [0., 0., 0., 0., 1., 0.],   # R
    [0., 0., 0., 0., 0., 1.],   # Rdot
    [1., 0., 0., 0., 0., 0.],   # u
    [0., 0., 1., 0., 0., 0.],   # v
])


class PDAEKF:
    def __init__(self, dt: float, q_ang: float = 8.0, q_range: float = 120.0,
                 gate: float = 30.0):
        self.dt = float(dt)
        self.gate = float(gate)
        f = np.array([[1.0, dt], [0.0, 1.0]])
        self.F = np.zeros((6, 6))
        for a in range(3):
            self.F[2*a:2*a+2, 2*a:2*a+2] = f
        qa = q_ang * np.array([[dt**4/4, dt**3/2], [dt**3/2, dt**2]])
        qr = q_range * np.array([[dt**4/4, dt**3/2], [dt**3/2, dt**2]])
        self.Q = np.zeros((6, 6))
        self.Q[0:2, 0:2] = qa; self.Q[2:4, 2:4] = qa; self.Q[4:6, 4:6] = qr
        # covariance diagonal FLOOR: a constant-velocity filter on a manoeuvring
        # target must not become over-confident, or a manoeuvre innovation gets
        # gated out and the track diverges. Floors keep S (and the Kalman gain)
        # responsive: angle ~0.3deg, angle-rate, range, range-rate.
        self.P_floor = np.array([0.005**2, 0.05**2, 0.005**2, 0.05**2, 15.0**2, 10.0**2])
        self.x = np.zeros(6)
        self.P = np.eye(6)

    def _apply_floor(self):
        d = np.diag(self.P).copy()
        lo = d < self.P_floor
        if lo.any():
            d = np.maximum(d, self.P_floor)
            self.P[np.diag_indices(6)] = d

    # ── initialisation from a (noisy) truth state ─────────────────────────────
    def init(self, pos, vel, ang_std=0.03, angrate_std=0.3, r_std=120.0, rdot_std=120.0):
        p = np.asarray(pos, float); ve = np.asarray(vel, float)
        R = np.linalg.norm(p) + 1e-9
        u, v = p[0]/R, p[1]/R
        rdot = float(ve @ p) / R
        udot = (ve[0] - u*rdot) / R
        vdot = (ve[1] - v*rdot) / R
        self.x = np.array([u, udot, v, vdot, R, rdot], float)
        self.P = np.diag([ang_std**2, angrate_std**2, ang_std**2, angrate_std**2,
                          r_std**2, rdot_std**2]).astype(float)

    def predicted_measurement(self):
        return _H @ (self.F @ self.x)

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    # ── PDA measurement update (linear) ───────────────────────────────────────
    def update(self, detections, Rm, pd, clutter_density):
        z_pred = _H @ self.x
        S = _H @ self.P @ _H.T + Rm
        S = 0.5 * (S + S.T)
        try:
            Sinv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            return 0, 1.0
        norm = 1.0 / np.sqrt(max(np.linalg.det(2.0 * np.pi * S), 1e-30))

        nus, lams = [], []
        for z in detections:
            nu = np.asarray(z, float) - z_pred
            d2 = float(nu @ Sinv @ nu)
            if d2 <= self.gate:
                nus.append(nu); lams.append(norm * np.exp(-0.5 * d2))
        if not nus:
            return 0, 1.0

        lams = np.array(lams)
        denom = clutter_density * (1.0 - pd * GATE_PROB) + pd * lams.sum()
        betas = pd * lams / denom
        beta0 = clutter_density * (1.0 - pd * GATE_PROB) / denom

        K = self.P @ _H.T @ Sinv
        nus = np.stack(nus)
        nu_bar = betas @ nus
        self.x = self.x + K @ nu_bar
        P_c = self.P - K @ S @ K.T
        spread = (betas[:, None, None] * (nus[:, :, None] * nus[:, None, :])).sum(0) \
            - np.outer(nu_bar, nu_bar)
        self.P = beta0 * self.P + (1.0 - beta0) * P_c + K @ spread @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self._apply_floor()
        return len(nus), float(beta0)

    # ── readouts ──────────────────────────────────────────────────────────────
    @property
    def uv(self):
        return self.x[0], self.x[2]

    @property
    def range(self):
        return float(self.x[4])

    @property
    def rdot(self):
        return float(self.x[5])

    @property
    def pos(self):
        u, v, R = self.x[0], self.x[2], self.x[4]
        w = np.sqrt(max(1.0 - u*u - v*v, 0.0))
        return R * np.array([u, v, w])

    @property
    def angle_cov_trace(self):
        return float(self.P[0, 0] + self.P[2, 2])

    @property
    def pos_cov_trace(self):
        return self.angle_cov_trace
