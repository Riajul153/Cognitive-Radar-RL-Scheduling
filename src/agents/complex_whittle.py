"""Whittle-index / marginal-productivity-index (MPI) scheduler for the COMPLEX
range-Doppler-angle scenario.

Same restless-bandit formulation and recovery-aware Whittle index as the angle-only
case (see ``whittle_scheduler.py``), but adapted to the complex environment:

  * the per-arm angular-uncertainty growth is taken from the actual PDA tracker's
    covariance recursion (linear KF in (u,udot,v,vdot,R,Rdot) with the covariance
    floor), rather than the angle-only UV-Kalman;
  * the MPI variant multiplies each arm's index by its predicted probability of
    detection P_d -- the radar-specific marginal productivity of a look (a look at
    an undetectable, far/faded target returns little), and skips arms whose P_d is
    below a floor.

The index-computation MDP (subsidised value iteration + bisection) is inherited
unchanged from the validated ``WhittleIndexScheduler``.
"""
from __future__ import annotations

import numpy as np
from src.estimation.pda_ekf import PDAEKF, _H
from src.agents.whittle_scheduler import WhittleIndexScheduler


class ComplexWhittleScheduler(WhittleIndexScheduler):
    def __init__(self, dt_dec, q_ang=8.0, q_range=120.0,
                 track_thresh_rad=np.radians(5.0), recover_rad=np.radians(25.0),
                 gamma=0.97, t_max=80, pd_floor=0.15, sigma_ang=0.012):
        self.t_max = int(t_max)
        self.gamma = gamma
        self.pd_floor = pd_floor

        # 1) angular-covariance growth of an un-looked arm, from the PDA tracker's
        #    (exact, state-independent) covariance recursion.
        kf = PDAEKF(dt=dt_dec, q_ang=q_ang, q_range=q_range)
        F, Q, Pf = kf.F, kf.Q, kf.P_floor
        Rm = np.diag([20.0**2, 6.0**2, sigma_ang**2, sigma_ang**2])

        def _floor(P):
            d = np.maximum(np.diag(P), Pf)
            P[np.diag_indices(6)] = d
            return P

        P = np.eye(6) * 1e2
        for _ in range(40):                      # converge the post-update covariance
            P = F @ P @ F.T + Q
            S = _H @ P @ _H.T + Rm
            K = P @ _H.T @ np.linalg.inv(S)
            P = _floor(P - K @ S @ K.T)
        traces = []
        for _ in range(self.t_max + 1):          # coast, recording angular cov trace
            traces.append(P[0, 0] + P[2, 2])
            P = F @ P @ F.T + Q
        self.trace = np.array(traces)
        sig2 = np.maximum(self.trace / 2.0, 1e-12)

        # 2) cost (out-of-lock prob) and recovery prob -- same Rayleigh model as the
        #    angle-only case; index peaks at "uncertain but still recoverable".
        self.cost = np.exp(-np.sin(track_thresh_rad) ** 2 / (2.0 * sig2))
        self.rho = 1.0 - np.exp(-np.sin(recover_rad) ** 2 / (2.0 * sig2))

        # 3) Whittle index for every age tau (inherited MDP solver)
        self.W = self._compute_indices()

    def schedule(self, env, mpi):
        best, bj = -1e18, 0
        for j in range(env.n):
            tau = int(np.searchsorted(self.trace, env.ekf[j].angle_cov_trace))
            w = float(self.W[min(tau, self.t_max)])
            if mpi:                               # marginal productivity = P_d * index
                pd, _ = env._pred_pd_ge(j)
                w = w * pd if pd >= self.pd_floor else w * 0.02
            if w > best:
                best, bj = w, j
        return bj


_CACHE = {}

def _get(env):
    key = (round(env.dt_dec, 5), env.q_ang, env.q_range)
    if key not in _CACHE:
        _CACHE[key] = ComplexWhittleScheduler(
            dt_dec=env.dt_dec, q_ang=env.q_ang, q_range=env.q_range,
            track_thresh_rad=env.track_thresh)
    return _CACHE[key]

def sched_whittle_c(env, state):
    return _get(env).schedule(env, mpi=False)

def sched_whittle_mpi_c(env, state):
    return _get(env).schedule(env, mpi=True)
