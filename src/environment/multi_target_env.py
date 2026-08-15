"""Multi-target cognitive beam-scheduling environment.

One phased-array beam, N maneuvering targets (Singer model), a hard look budget
of one illumination per decision step. A shared UV-Kalman bank does the
ESTIMATION for every policy; the only thing a policy controls is the SCHEDULE
(which target to illuminate next). This isolates the contribution to the
sensor-management decision, where the classical estimator has no native answer.

Physics:
  - GroundPlaneDipoleArray + conjugate-phase beamforming. The ground-plane-backed
    half-wave-dipole element pattern lives in the array manifold, so it physically
    attenuates the monopulse sum/difference power (lower SNR, higher noise, and a
    detection drop-out in a deep fade) while leaving the Delta/Sigma angle ratio
    unbiased. The base SNR is set so the boresight operating point matches the
    isotropic-element case, isolating the effect of the element-pattern fades.
  - MonopulseProcessor with the CORRECTED (Im) discriminant

When a target is illuminated, the beam is pointed at that target's current
estimate; the monopulse returns a noisy direction-cosine error of the TRUE
target relative to the beam (so a stale estimate yields an off-beam, low-power,
noisy measurement -> tracks can be lost if revisited too late). Targets that are
not illuminated coast on the Kalman prior and their uncertainty grows.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.antenna.array import UniformPlanarArray, GroundPlaneDipoleArray
from src.antenna.beamformer import Beamformer
from src.antenna.monopulse import MonopulseProcessor
from src.antenna.steering import compute_optimal_phases, angular_distance
from src.target.dynamics import AerialTarget


# ── Dipole element pattern (realized-gain ceiling, same model as the paper) ──
class DipoleBeamformer(Beamformer):
    def _dipole_element_factor(self, theta, phi):
        cos_gamma = np.sin(theta) * np.cos(phi)
        sin_gamma = np.sqrt(1.0 - cos_gamma**2 + 1e-12)
        return (np.cos((np.pi / 2.0) * cos_gamma) / sin_gamma) ** 2

    def compute_gain_at_target(self, target_theta, target_phi):
        af = super().compute_gain_at_target(target_theta, target_phi)
        return float(af * self._dipole_element_factor(target_theta, target_phi))


# ── Lean constant-velocity Kalman filter in direction-cosine (u,v) space ─────
class UVKalman:
    def __init__(self, dt: float, q_accel: float = 4.0, r_nom: float = 0.012):
        self.dt = dt
        self.F = np.array([[1, dt, 0, 0], [0, 1, 0, 0],
                           [0, 0, 1, dt], [0, 0, 0, 1]], float)
        q = q_accel
        self.Q = np.array([
            [dt**4/4*q, dt**3/2*q, 0, 0],
            [dt**3/2*q, dt**2*q,   0, 0],
            [0, 0, dt**4/4*q, dt**3/2*q],
            [0, 0, dt**3/2*q, dt**2*q]], float)
        self.H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], float)
        self.r_nom = r_nom**2
        self.x = np.zeros(4)
        self.P = np.eye(4)

    def init(self, u, v):
        self.x = np.array([u, 0.0, v, 0.0], float)
        self.P = np.diag([self.r_nom, 1.0, self.r_nom, 1.0])

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, u_meas, v_meas, power):
        R = np.eye(2) * (self.r_nom / max(power, 1e-3) ** 2)
        z = np.array([u_meas, v_meas])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    @property
    def uv(self):
        return self.x[0], self.x[2]

    @property
    def cov_trace(self):
        return float(self.P[0, 0] + self.P[2, 2])


def _uv_to_angles(u, v):
    rho = min(np.hypot(u, v), 0.999)
    return np.arcsin(rho), np.arctan2(v, u)


# Ground-plane height (wavelengths) for the dipole element model. 0.25 lambda
# places the element-pattern peak at boresight and the fade null at the horizon.
GROUND_HEIGHT_WL = 0.25

# Shared operating scenario (used by training, eval, and the gap analysis) so
# every policy is compared on identical physics.
HARD_TARGET_CONFIG = dict(
    initial_range_min=3000.0, initial_range_max=8000.0,
    altitude_min=300.0, altitude_max=5000.0,
    max_speed=400.0, max_acceleration=70.0,
    acceleration_std=45.0, correlation_time=1.5,
    azimuth_range_deg=120.0, elevation_range_deg=120.0,
)


def make_scheduling_env(n_targets=8, look_duration=12, n_decisions=150):
    """Factory for the standard operating scenario (no eager reset)."""
    return MultiTargetSchedulingEnv(
        n_targets=n_targets, look_duration=look_duration,
        n_decisions=n_decisions, target_config=HARD_TARGET_CONFIG)


class MultiTargetSchedulingEnv(gym.Env):
    """Gym env: action = which target to illuminate (Discrete(N))."""
    metadata = {"render_modes": []}

    N_FEAT = 7  # per-target observation features

    def __init__(
        self,
        n_targets: int = 5,
        n_rows: int = 8,
        n_cols: int = 8,
        dt: float = 0.01,
        look_duration: int = 5,      # physics sub-steps advanced per decision
        n_decisions: int = 100,      # decisions per episode (-> 5 s with the above)
        mono_slope: float = 0.87,
        coast_power: float = 0.05,   # below this, illumination yields no usable update
        track_thresh_deg: float = 5.0,
        loss_thresh_deg: float = 25.0,
        target_config: dict | None = None,
        ground_height_wl: float = GROUND_HEIGHT_WL,
        snr_db: float = 26.0,        # set so the boresight (no-fade) operating point
                                     # matches the original isotropic-element scenario
        seed: int | None = None,
    ):
        super().__init__()
        self.n = n_targets
        self.dt = dt
        self.look_duration = look_duration
        self.n_decisions = n_decisions
        self.s = mono_slope
        self.coast_power = coast_power
        self.track_thresh = np.radians(track_thresh_deg)
        self.loss_thresh = np.radians(loss_thresh_deg)
        self.tcfg = dict(target_config or {})

        # Ground-plane-backed half-wave-dipole elements: the element pattern lives
        # in the array manifold, so the monopulse measurement is physically
        # attenuated in a fade (lower power, higher noise) and a plain
        # conjugate-phase beamformer is all that is needed.
        self.array = GroundPlaneDipoleArray(
            n_rows, n_cols, 10.0e9, 0.5, ground_height_wl=ground_height_wl)
        self.beamformer = Beamformer(self.array)
        self.monopulse = MonopulseProcessor(self.array, snr_db=snr_db)
        self.monopulse.beamformer = self.beamformer
        self.hpbw = self.array.half_power_beamwidth

        self.targets = [AerialTarget(dt=dt, **self.tcfg) for _ in range(self.n)]
        self.ekf = [UVKalman(dt=dt * look_duration) for _ in range(self.n)]
        self.time_since = np.zeros(self.n)
        self.lost = np.zeros(self.n, dtype=bool)

        self.action_space = spaces.Discrete(self.n)
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(self.n * self.N_FEAT,), dtype=np.float32)
        self._step = 0
        if seed is not None:
            self.reset(seed=seed)

    # ── helpers ──────────────────────────────────────────────────────────
    def _true_uv(self, j):
        th, ph = self.targets[j].get_angular_position()
        return np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)

    def _element_factor(self, u, v):
        # Ground-plane dipole element power pattern G_e at the (u, v) direction.
        th, ph = _uv_to_angles(u, v)
        return float(self.array.element_gain(th, ph))

    def _track_err(self, j):
        tu, tv = self._true_uv(j)
        tth, tph = _uv_to_angles(tu, tv)
        eu, ev = self.ekf[j].uv
        eth, eph = _uv_to_angles(eu, ev)
        return angular_distance(tth, tph, eth, eph)

    def track_errors(self):
        return np.array([self._track_err(j) for j in range(self.n)])

    def _get_obs(self):
        feats = []
        for j in range(self.n):
            eu, ev = self.ekf[j].uv
            ud, vd = self.ekf[j].x[1], self.ekf[j].x[3]
            unc = np.sqrt(max(self.ekf[j].cov_trace, 0.0))
            ef = self._element_factor(eu, ev)
            feats += [eu, ev, 20.0 * ud, 20.0 * vd,
                      np.clip(10.0 * unc, 0, 5),
                      np.clip(self.time_since[j] / 20.0, 0, 5),
                      ef]
        return np.array(feats, dtype=np.float32)

    # ── gym API ──────────────────────────────────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        base = 0 if seed is None else int(seed)
        for j, t in enumerate(self.targets):
            seed_j = int((base * 1000003 + j * 9973 + 1) % (2**31 - 1))
            t.rng = np.random.RandomState(seed_j)
            t.reset()
            tu, tv = self._true_uv(j)
            self.ekf[j].init(tu, tv)            # track initiation = initial detection
        self.time_since[:] = 0
        self.lost[:] = False
        self._step = 0
        return self._get_obs(), {}

    def step(self, action):
        i = int(action)

        # 1) time update for every track
        for k in range(self.n):
            self.ekf[k].predict()
            self.time_since[k] += 1

        # 2) illuminate target i: point beam at its estimate, measure the truth
        eu, ev = self.ekf[i].uv
        b_th, b_ph = _uv_to_angles(eu, ev)
        self.beamformer.set_weights(compute_optimal_phases(self.array, b_th, b_ph))
        t_th, t_ph = self.targets[i].get_angular_position()
        err_el, err_az, power = self.monopulse.compute_error_signals(
            self.beamformer, t_th, t_ph, self.targets[i].rng)

        if power >= self.coast_power:
            u_meas = eu + err_el / self.s
            v_meas = ev + err_az / self.s
            self.ekf[i].update(u_meas, v_meas, power)
            self.time_since[i] = 0

        # 3) advance the world by the look duration
        for _ in range(self.look_duration):
            for t in self.targets:
                t.step()

        # 4) bookkeeping, reward
        errs = self.track_errors()
        in_track = errs <= self.track_thresh
        newly_lost = (errs > self.loss_thresh) & (~self.lost)
        self.lost |= errs > self.loss_thresh

        reward = float(in_track.mean()) - 0.5 * float(newly_lost.sum())
        self._step += 1
        truncated = self._step >= self.n_decisions
        info = {
            "errors_deg": np.degrees(errs),
            "in_track_frac": float(in_track.mean()),
            "n_lost": int(self.lost.sum()),
            "mean_error_deg": float(np.degrees(errs).mean()),
        }
        return self._get_obs(), reward, False, truncated, info


# ── Heuristic schedulers (classical sensor-management baselines) ─────────────
# All respect a variable active-target count via env.active (defaults to env.n).
def _na(env):
    return int(getattr(env, "active", env.n))

def sched_round_robin(env, obs, state):
    na = _na(env)
    j = state.get("rr", 0) % na
    state["rr"] = j + 1
    return j

def sched_longest_since(env, obs, state):
    na = _na(env)
    return int(np.argmax(env.time_since[:na]))

def sched_max_cov(env, obs, state):
    na = _na(env)
    return int(np.argmax([env.ekf[j].cov_trace for j in range(na)]))

def sched_max_cov_null_aware(env, obs, state):
    # most uncertain track, but skip targets predicted to be deep in a null
    scores = []
    for j in range(_na(env)):
        eu, ev = env.ekf[j].uv
        ef = env._element_factor(eu, ev)
        scores.append(env.ekf[j].cov_trace * (ef if ef > 0.1 else 0.02))
    return int(np.argmax(scores))

def sched_smart(env, obs, state):
    # Strong CLASSICAL baseline (no privileged info): most-uncertain track that
    # is not predicted to be in a deep null.
    na = _na(env)
    best, bj, any_ok = -1e9, 0, False
    for j in range(na):
        eu, ev = env.ekf[j].uv
        if env._element_factor(eu, ev) < 0.08:      # predicted deep null: skip
            continue
        any_ok = True
        v = env.ekf[j].cov_trace
        if v > best:
            best, bj = v, j
    return bj if any_ok else int(np.argmax(env.time_since[:na]))


def sched_oracle(env, obs, state):
    # Privileged UPPER BOUND: preserve the most tracks. Refresh the most-at-risk
    # track that is still RECOVERABLE (within reach of a look) and measurable
    # (not in a deep null); never waste looks on already-lost or unmeasurable
    # targets. Uses true errors + true element factor (bound only).
    na = _na(env)
    recover = np.radians(18.0)
    best, bj, found = -1e9, 0, False
    for j in range(na):
        tu, tv = env._true_uv(j)
        if env._element_factor(tu, tv) <= 0.1:       # can't measure now
            continue
        if env._track_err(j) > recover:              # effectively lost: skip
            continue
        found = True
        e = env._track_err(j)
        if e > best:                                 # most at-risk recoverable
            best, bj = e, j
    if not found:
        return int(np.argmax([env.ekf[j].cov_trace for j in range(na)]))
    return bj


# ── Variable-N environment (padding + validity masking) ──────────────────────
class MultiTargetSchedulingEnvVarN(MultiTargetSchedulingEnv):
    """Pads to ``max_targets`` slots; the number of ACTIVE targets is sampled per
    episode in [min_targets, max_targets]. Active targets occupy slots
    0..active-1; padded slots carry a zero feature vector with a validity flag of
    0. The per-track feature gains an 8th entry (the validity flag) so a masking
    policy can ignore padding. Only the equivariant set policy can be trained this
    way; a fixed-output policy cannot.
    """
    N_FEAT_V = MultiTargetSchedulingEnv.N_FEAT + 1   # 8

    def __init__(self, max_targets=12, min_targets=4, **kw):
        super().__init__(n_targets=max_targets, **kw)
        self.max_targets = max_targets
        self.min_targets = min_targets
        self.active = max_targets
        self.observation_space = spaces.Box(
            low=-5.0, high=5.0, shape=(max_targets * self.N_FEAT_V,), dtype=np.float32)
        # action_space stays Discrete(max_targets)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)                      # resets all max_targets tracks
        self.active = int(self.np_random.integers(self.min_targets, self.max_targets + 1))
        return self._get_obs(), {}

    def _get_obs(self):
        feats = []
        for j in range(self.max_targets):
            if j < self.active:
                eu, ev = self.ekf[j].uv
                ud, vd = self.ekf[j].x[1], self.ekf[j].x[3]
                unc = np.sqrt(max(self.ekf[j].cov_trace, 0.0))
                ef = self._element_factor(eu, ev)
                feats += [eu, ev, 20.0 * ud, 20.0 * vd,
                          np.clip(10.0 * unc, 0, 5),
                          np.clip(self.time_since[j] / 20.0, 0, 5), ef, 1.0]
            else:
                feats += [0.0] * self.N_FEAT_V        # padding, valid flag = 0
        return np.array(feats, dtype=np.float32)

    def step(self, action):
        i = int(action)
        na = self.active
        for k in range(na):
            self.ekf[k].predict()
            self.time_since[k] += 1
        if i < na:                                     # illuminate (policy masks padding)
            eu, ev = self.ekf[i].uv
            b_th, b_ph = _uv_to_angles(eu, ev)
            self.beamformer.set_weights(compute_optimal_phases(self.array, b_th, b_ph))
            t_th, t_ph = self.targets[i].get_angular_position()
            err_el, err_az, power = self.monopulse.compute_error_signals(
                self.beamformer, t_th, t_ph, self.targets[i].rng)
            if power >= self.coast_power:
                self.ekf[i].update(eu + err_el / self.s, ev + err_az / self.s, power)
                self.time_since[i] = 0
        for _ in range(self.look_duration):
            for k in range(na):
                self.targets[k].step()
        errs = np.array([self._track_err(k) for k in range(na)])
        in_track = errs <= self.track_thresh
        newly_lost = (errs > self.loss_thresh) & (~self.lost[:na])
        self.lost[:na] |= errs > self.loss_thresh
        reward = float(in_track.mean()) - 0.5 * float(newly_lost.sum())
        self._step += 1
        truncated = self._step >= self.n_decisions
        info = {"in_track_frac": float(in_track.mean()), "n_lost": int(self.lost[:na].sum()),
                "mean_error_deg": float(np.degrees(errs).mean()), "active": na}
        return self._get_obs(), reward, False, truncated, info


def make_varn_env(max_targets=12, min_targets=4, look_duration=12, n_decisions=150):
    return MultiTargetSchedulingEnvVarN(
        max_targets=max_targets, min_targets=min_targets, look_duration=look_duration,
        n_decisions=n_decisions, target_config=HARD_TARGET_CONFIG)
