"""Complex cognitive-radar beam-scheduling environment (range-Doppler-angle).

A deliberately hard, hardware-realistic scenario built so a *learned* scheduler can
show an advantage that myopic classical schedulers cannot, and so the policy can be
ported to a higher-fidelity simulator (e.g. CARLA) later. Relative to the
angle-only environment it adds, all physically:

  * 3D range-Doppler-angle sensing -- each look measures range R, range-rate Rdot
    (Doppler) and the two direction cosines (u,v) via monopulse.
  * Radar-equation SNR -- SNR falls as R^-4 and with element-pattern fade, so
    distant / faded targets are detected less reliably and measured more noisily.
  * Probability of detection P_d < 1 -- a look can simply miss (Swerling/Marcum).
  * Environmental clutter -- a Poisson number of false detections per dwell,
    uniform in the beam footprint x range-gate x Doppler band; the shared tracker
    must do data association (PDA) to survive them.
  * Mutual coupling -- a coupling matrix distorts the *measured* manifold (the
    beamformer assumes the ideal one), biasing/raising the noise of the monopulse.

The estimator is a shared bank of 3D EKF+PDA trackers (``PDAEKF``); every policy --
classical or learned -- uses it, so only the SCHEDULE differs. The observation is a
set of *simulator-agnostic belief features* (estimate, uncertainty, predicted
detectability, association ambiguity), not raw physics, so the trained policy is
portable. ``difficulty`` in [0,1] drives a curriculum, and ``randomize`` enables
per-episode domain randomization of every nuisance parameter for sim-to-real
robustness.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.antenna.array import GroundPlaneDipoleArray
from src.antenna.coupling import coupling_matrix
from src.antenna.steering import compute_optimal_phases
from src.estimation.pda_ekf import PDAEKF
from src.target.dynamics import AerialTarget
from src.environment.multi_target_env import HARD_TARGET_CONFIG, _uv_to_angles


def _swerling_pd(snr_lin, p_fa=1e-4):
    """Probability of detection vs linear SNR (non-fluctuating Marcum approx)."""
    return float(np.clip(p_fa ** (1.0 / (1.0 + max(snr_lin, 1e-3))), 0.0, 0.999))


class ComplexRadarEnv(gym.Env):
    metadata = {"render_modes": []}
    N_FEAT = 10                      # per-track observation features

    def __init__(
        self,
        n_targets: int = 8,
        n_rows: int = 8,
        n_cols: int = 8,
        dt: float = 0.01,
        look_duration: int = 12,
        n_decisions: int = 150,
        # --- nominal (hardest) physics; curriculum/DR scale these down ---
        snr_ref_db: float = 34.0,    # boresight SNR at the reference range
        r_ref: float = 5000.0,
        clutter_rate: float = 2.5,   # mean false detections per dwell
        coupling_db: float = -12.0,
        sigma_R0: float = 15.0,      # range / Doppler / angle noise at SNR_ref
        sigma_Rdot0: float = 4.0,
        p_fa: float = 1e-4,
        range_gate: float = 1200.0,  # +/- clutter range window (m)
        doppler_band: float = 300.0, # +/- clutter range-rate window (m/s)
        foot_uv: float = 0.12,       # +/- clutter angular footprint (direction cosine)
        track_thresh_deg: float = 5.0,
        loss_thresh_deg: float = 25.0,
        q_ang: float = 6.0,
        q_range: float = 40.0,
        target_config: dict | None = None,
        difficulty: float = 1.0,     # curriculum knob in [0,1]
        randomize: bool = False,     # per-episode domain randomization
        seed: int | None = None,
    ):
        super().__init__()
        self.n = n_targets
        self.dt = dt
        self.look_duration = look_duration
        self.n_decisions = n_decisions
        self.r_ref = r_ref
        self.p_fa = p_fa
        self.track_thresh = np.radians(track_thresh_deg)
        self.loss_thresh = np.radians(loss_thresh_deg)
        self.q_ang, self.q_range = q_ang, q_range
        self.tcfg = dict(target_config or HARD_TARGET_CONFIG)
        self.difficulty = float(difficulty)
        self.randomize = bool(randomize)

        # nominal physics (episode values are derived from these in reset)
        self._nom = dict(snr_ref_db=snr_ref_db, clutter_rate=clutter_rate,
                         coupling_db=coupling_db, sigma_R0=sigma_R0,
                         sigma_Rdot0=sigma_Rdot0, range_gate=range_gate,
                         doppler_band=doppler_band, foot_uv=foot_uv)

        # array + monopulse difference masks (built once)
        self.array = GroundPlaneDipoleArray(n_rows, n_cols, 10.0e9, 0.5, ground_height_wl=0.25)
        self.N_el = self.array.n_elements
        s = np.ones((n_rows, n_cols)); s[:n_rows // 2, :] = -1.0
        self._el_signs = s.flatten()
        s = np.ones((n_rows, n_cols)); s[:, :n_cols // 2] = -1.0
        self._az_signs = s.flatten()
        self.hpbw = self.array.half_power_beamwidth
        self.mono_slope = 1.6 / max(self.hpbw, 1e-6)

        self.targets = [AerialTarget(dt=dt, **self.tcfg) for _ in range(self.n)]
        self.dt_dec = dt * look_duration
        self.ekf = [PDAEKF(dt=self.dt_dec, q_ang=q_ang, q_range=q_range)
                    for _ in range(self.n)]
        self.time_since = np.zeros(self.n)
        self.lost = np.zeros(self.n, dtype=bool)
        self._ambig = np.zeros(self.n)        # last-look association ambiguity (beta0)
        self._missed = np.zeros(self.n)       # 1 if last look missed the target

        self.action_space = spaces.Discrete(self.n)
        self.observation_space = spaces.Box(-5.0, 5.0, (self.n * self.N_FEAT,), np.float32)
        self._step = 0
        if seed is not None:
            self.reset(seed=seed)

    def set_difficulty(self, d: float):
        """Curriculum hook: set the scenario difficulty in [0, 1] (1 = hardest)."""
        self.difficulty = float(np.clip(d, 0.0, 1.0))

    # ── per-episode physics (curriculum + domain randomization) ───────────────
    def _sample_episode_physics(self):
        d = self.difficulty
        nom = self._nom
        if self.randomize:
            rs = self.np_random
            # easier than nominal at low difficulty; randomized around the scaled point.
            # higher SNR, no clutter, and WEAKER (more negative dB) coupling = easier.
            self.snr_ref = 10 ** ((nom["snr_ref_db"] + (1 - d) * 8 + rs.uniform(-2, 4)) / 10)
            self.clutter_rate = nom["clutter_rate"] * d * rs.uniform(0.5, 1.3)
            self.coupling_db = nom["coupling_db"] - (1 - d) * 13 + rs.uniform(-3, 3)
            self.sig_scale = rs.uniform(0.8, 1.3)
        else:
            self.snr_ref = 10 ** ((nom["snr_ref_db"] + (1 - d) * 8) / 10)
            self.clutter_rate = nom["clutter_rate"] * d
            self.coupling_db = nom["coupling_db"] - (1 - d) * 13
            self.sig_scale = 1.0
        self.sigma_R = nom["sigma_R0"] * self.sig_scale
        self.sigma_Rdot = nom["sigma_Rdot0"] * self.sig_scale
        self.range_gate, self.doppler_band, self.foot_uv = (
            nom["range_gate"], nom["doppler_band"], nom["foot_uv"])
        self.C = coupling_matrix(self.array.element_positions, self.array.wavelength,
                                 self.coupling_db)
        self._clutter_vol = (2 * self.range_gate) * (2 * self.doppler_band) * \
            (2 * self.foot_uv) ** 2

    # ── geometry helpers ──────────────────────────────────────────────────────
    def _true_state(self, j):
        p = self.targets[j].get_position(); v = self.targets[j].get_velocity()
        R = np.linalg.norm(p) + 1e-9
        return p, v, R

    def _true_meas(self, j):
        p, v, R = self._true_state(j)
        return np.array([R, (p @ v) / R, p[0] / R, p[1] / R])

    def _ang_err(self, j):
        p, _, R = self._true_state(j)
        pe = self.ekf[j].pos; Re = np.linalg.norm(pe) + 1e-9
        c = np.clip((p @ pe) / (R * Re), -1.0, 1.0)
        return float(np.arccos(c))

    def track_errors(self):
        return np.array([self._ang_err(j) for j in range(self.n)])

    # ── monopulse with element pattern + mutual coupling ──────────────────────
    def _monopulse_uv(self, est_uv, true_th, true_ph, rng):
        b_th, b_ph = _uv_to_angles(*est_uv)
        w = np.exp(1j * compute_optimal_phases(self.array, b_th, b_ph))   # ideal beam
        a = self.array.get_steering_vector(true_th, true_ph)
        a = (self.C @ a) * self.array.element_field(true_th, true_ph)     # coupled + element
        sig = np.dot(w, a)
        sig_p = float(np.abs(sig) ** 2)
        if sig_p < 1e-12:
            return est_uv[0], est_uv[1], 0.0
        d_el = np.dot(self._el_signs * w, a)
        d_az = np.dot(self._az_signs * w, a)
        err_el = float(np.imag(d_el * np.conj(sig)) / sig_p) / self.mono_slope
        err_az = float(np.imag(d_az * np.conj(sig)) / sig_p) / self.mono_slope
        g_af = sig_p / (self.N_el ** 2)                                   # realized array+elem+coupling gain
        return est_uv[0] + err_el, est_uv[1] + err_az, g_af

    # ── gym API ───────────────────────────────────────────────────────────────
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        base = 0 if seed is None else int(seed)
        self._sample_episode_physics()
        for j, t in enumerate(self.targets):
            t.rng = np.random.RandomState(int((base * 1000003 + j * 9973 + 1) % (2**31 - 1)))
            t.reset()
            p, v, _ = self._true_state(j)
            self.ekf[j].init(p + self.np_random.normal(0, 40, 3),
                             v + self.np_random.normal(0, 60, 3))
        self.time_since[:] = 0
        self.lost[:] = False
        self._ambig[:] = 0.0
        self._missed[:] = 0.0
        self._step = 0
        return self._get_obs(), {}

    def _realized_snr(self, R, g_af):
        return self.snr_ref * (self.r_ref / max(R, 1.0)) ** 4 * max(g_af, 1e-4)

    def step(self, action):
        i = int(action)
        rng = self.targets[i].rng

        for k in range(self.n):
            self.ekf[k].predict()
            self.time_since[k] += 1

        # illuminate target i: point at estimate, measure truth through the channel
        est_uv = self.ekf[i].uv
        p, v, R = self._true_state(i)
        th, ph = self.targets[i].get_angular_position()
        u_meas, v_meas, g_af = self._monopulse_uv(est_uv, th, ph, rng)
        snr = self._realized_snr(R, g_af)
        pd = _swerling_pd(snr, self.p_fa)
        # measurement noise ~ 1/sqrt(SNR) (CRLB) with realistic floors: a monopulse
        # has an angular accuracy floor (calibration/glint ~0.01 direction cosine),
        # and range/Doppler resolution floors. Without the floor the gate becomes
        # unphysically tight and rejects good (slightly-lagged) detections.
        snr_gain = np.sqrt(max(snr, 0.1) / self.snr_ref)
        s_ang = max(1.0 / (self.mono_slope * np.sqrt(2.0 * max(snr, 0.05))), 0.010)
        s_R = float(np.clip(self.sigma_R / max(snr_gain, 1e-3), 8.0, 4 * self.sigma_R))
        s_Rd = float(np.clip(self.sigma_Rdot / max(snr_gain, 1e-3), 3.0, 4 * self.sigma_Rdot))
        Rm = np.diag([s_R**2, s_Rd**2, s_ang**2, s_ang**2])

        # build the detection list (data association problem)
        zt = self._true_meas(i)
        est_pm = self.ekf[i].predicted_measurement()        # beam/gate centre
        dets, hit = [], False
        if rng.rand() < pd:                                  # target detected
            z = np.array([zt[0] + rng.normal(0, s_R), zt[1] + rng.normal(0, s_Rd),
                          u_meas + rng.normal(0, s_ang), v_meas + rng.normal(0, s_ang)])
            dets.append(z); hit = True
        n_cl = rng.poisson(self.clutter_rate)
        half = np.array([self.range_gate, self.doppler_band, self.foot_uv, self.foot_uv])
        for _ in range(n_cl):                                # clutter in beam/gate box
            dets.append(est_pm + (rng.random(4) * 2 - 1) * half)
        rng.shuffle(dets)
        lam = self.clutter_rate / max(self._clutter_vol, 1e-12)
        n_gated, beta0 = self.ekf[i].update(dets, Rm, pd, lam)
        self._ambig[i] = beta0
        self._missed[i] = 0.0 if hit else 1.0
        self.time_since[i] = 0 if n_gated > 0 else self.time_since[i]

        for _ in range(self.look_duration):
            for t in self.targets:
                t.step()

        errs = self.track_errors()
        in_track = errs <= self.track_thresh
        newly_lost = (errs > self.loss_thresh) & (~self.lost)
        self.lost |= errs > self.loss_thresh
        reward = float(in_track.mean()) - 0.5 * float(newly_lost.sum())
        self._step += 1
        truncated = self._step >= self.n_decisions
        info = {"in_track_frac": float(in_track.mean()), "n_lost": int(self.lost.sum()),
                "mean_error_deg": float(np.degrees(errs).mean()),
                "clutter_rate": float(self.clutter_rate), "difficulty": self.difficulty}
        return self._get_obs(), reward, False, truncated, info

    # ── observation: simulator-agnostic belief features ──────────────────────
    def _pred_pd_ge(self, j):
        eu, ev = self.ekf[j].uv
        th, ph = _uv_to_angles(eu, ev)
        ge = self.array.element_gain(th, ph)
        R = self.ekf[j].range
        snr = self._realized_snr(R, ge)                       # uses estimate (observable)
        return _swerling_pd(snr, self.p_fa), ge

    def _track_feats(self, j):
        eu, ev = self.ekf[j].uv
        R = self.ekf[j].range
        rdot = self.ekf[j].rdot
        ang_unc = np.sqrt(max(self.ekf[j].angle_cov_trace, 0.0))
        pd, ge = self._pred_pd_ge(j)
        return [eu, ev,
                np.clip((R - self.r_ref) / 4000.0, -3, 3),
                np.clip(rdot / 300.0, -3, 3),
                np.clip(20.0 * ang_unc, 0, 5),
                np.clip(self.time_since[j] / 20.0, 0, 5),
                ge, pd,
                self._ambig[j], self._missed[j]]

    def _get_obs(self):
        return np.array([f for j in range(self.n) for f in self._track_feats(j)],
                        dtype=np.float32)


def make_complex_env(n_targets=8, difficulty=1.0, randomize=True, **kw):
    return ComplexRadarEnv(n_targets=n_targets, difficulty=difficulty,
                           randomize=randomize, target_config=HARD_TARGET_CONFIG, **kw)
