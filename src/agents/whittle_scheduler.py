"""Whittle-index (restless multi-armed bandit) scheduler for beam scheduling.

Multi-target sensor scheduling is a restless bandit: each target is an arm whose
state is its track uncertainty; *activating* an arm (looking at it) resets the
uncertainty, while *passive* arms drift and deteriorate. The Whittle index gives
the principled, near-optimal index policy for this class (La Scala & Moran 2006;
Nino-Mora's marginal-productivity index). It is the standard classical baseline
for sensor management and is far stronger than round-robin or greedy max-variance.

We model one arm as a deteriorating restart process parametrized by the time
since its last good update, tau:
  * the position-covariance trace P(tau) is obtained from the actual UV-Kalman
    predict recursion (deterministic between looks);
  * the per-step cost is the probability the track is out of lock,
    c(tau) = 1 - exp(-thresh^2 / (2 sigma^2(tau)))  (Rayleigh tail), which
    SATURATES to 1 for a lost track -- so the index stops chasing hopeless arms,
    unlike greedy max-covariance;
  * passive: tau -> tau+1 ; active: tau -> 0.
The Whittle index W(tau) is the passivity subsidy that makes activating and not
activating indifferent at state tau, computed by bisection over the subsidized
per-arm MDP. The null-aware variant additionally refuses to activate an arm whose
predicted element gain is in a deep fade (a look there cannot reset it).
"""
from __future__ import annotations

import numpy as np
from src.environment.multi_target_env import UVKalman


class WhittleIndexScheduler:
    def __init__(self, dt=0.01, look_duration=12, q_accel=4.0, r_nom=0.012,
                 track_thresh_rad=np.radians(5.0), recover_rad=np.radians(25.0),
                 gamma=0.97, t_max=80, null_floor=0.08):
        self.t_max = int(t_max)
        self.null_floor = null_floor
        self.gamma = gamma

        # 1) deterministic position-covariance growth of an un-looked arm
        kf = UVKalman(dt * look_duration, q_accel=q_accel, r_nom=r_nom)
        kf.init(0.0, 0.0)
        kf.predict(); kf.update(0.0, 0.0, power=1.0)   # post-update (reset) covariance
        traces = []
        for _ in range(self.t_max + 1):
            traces.append(kf.cov_trace)        # P[uu]+P[vv] (position only)
            kf.predict()
        self.trace = np.array(traces)
        sig2 = np.maximum(self.trace / 2.0, 1e-9)

        # 2) per-step cost = P(track out of lock). Radial direction-cosine error is
        # Rayleigh, so P(error > thresh) = exp(-thresh^2 / 2 sigma^2): ~0 just after
        # a look, saturating to 1 as the track drifts (lost track = bounded max cost).
        self.cost = np.exp(-np.sin(track_thresh_rad) ** 2 / (2.0 * sig2))

        # 3) recovery probability of a look: the beam aims at the (drifting) estimate,
        # so it recovers the track only if the true target is still within reach,
        # P(error < recover_rad) = 1 - exp(-recover_rad^2 / 2 sigma^2). This DROPS as
        # the track drifts -- so a look at a hopeless track is wasted, and its index
        # falls (unlike greedy max-covariance, which keeps chasing it).
        self.rho = 1.0 - np.exp(-np.sin(recover_rad) ** 2 / (2.0 * sig2))

        # 4) Whittle index for every age tau via the subsidy MDP
        self.W = self._compute_indices()

    # ── subsidized per-arm value iteration (imperfect-recovery activation) ────
    def _value(self, lam):
        c, g, T, rho = self.cost, self.gamma, self.t_max, self.rho
        nxt = np.minimum(np.arange(T + 1) + 1, T)
        V = np.zeros(T + 1)
        for _ in range(500):
            passive = c - lam + g * V[nxt]                       # subsidy for passivity
            active = c + g * (rho * V[0] + (1.0 - rho) * V[nxt])  # recover w.p. rho
            Vn = np.minimum(passive, active)
            if np.max(np.abs(Vn - V)) < 1e-10:
                V = Vn
                break
            V = Vn
        return V

    def _advantage(self, tau, lam):
        """active_cost - passive_cost at state tau (root in lam = Whittle index)."""
        V = self._value(lam)
        nxt = min(tau + 1, self.t_max)
        passive = -lam + self.gamma * V[nxt]
        active = self.gamma * (self.rho[tau] * V[0] + (1.0 - self.rho[tau]) * V[nxt])
        return active - passive               # increasing in lam

    def _compute_indices(self):
        W = np.zeros(self.t_max + 1)
        for tau in range(self.t_max + 1):
            lo, hi = 0.0, 1.0 / (1.0 - self.gamma)   # index <= max cost-to-go gap
            for _ in range(44):
                mid = 0.5 * (lo + hi)
                if self._advantage(tau, mid) > 0:
                    hi = mid
                else:
                    lo = mid
            W[tau] = 0.5 * (lo + hi)
        return W

    # ── runtime ──────────────────────────────────────────────────────────────
    def index_of(self, cov_trace):
        """Map a track's current covariance trace to its Whittle index."""
        tau = int(np.searchsorted(self.trace, cov_trace))   # trace is increasing
        return float(self.W[min(tau, self.t_max)])

    def schedule(self, env, null_aware):
        na = int(getattr(env, "active", env.n))
        best, bj, any_ok = -1e18, 0, False
        for j in range(na):
            if null_aware:
                eu, ev = env.ekf[j].uv
                if env._element_factor(eu, ev) < self.null_floor:
                    continue                  # a look in a deep null cannot reset it
            any_ok = True
            w = self.index_of(env.ekf[j].cov_trace)
            if w > best:
                best, bj = w, j
        if not any_ok:                        # everything in a null -> most uncertain
            return int(np.argmax([env.ekf[j].cov_trace for j in range(na)]))
        return bj


# ── module-level scheduler functions (cached) for the eval harness ───────────
_CACHE = {}

def _get(env):
    key = (round(env.dt, 5), env.look_duration)
    if key not in _CACHE:
        _CACHE[key] = WhittleIndexScheduler(
            dt=env.dt, look_duration=env.look_duration,
            track_thresh_rad=env.track_thresh)
    return _CACHE[key]

def sched_whittle(env, obs, state):
    return _get(env).schedule(env, null_aware=False)

def sched_whittle_null(env, obs, state):
    return _get(env).schedule(env, null_aware=True)
