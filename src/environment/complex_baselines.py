"""Classical scheduling baselines for the complex range-Doppler-angle environment.

All operate on the SAME shared PDA-EKF bank as the learned policy; only the choice
of which track to look at differs. Signature: ``fn(env, state) -> int``.
"""
from __future__ import annotations

import numpy as np


def sched_rr(env, state):
    j = state.get("rr", 0) % env.n
    state["rr"] = j + 1
    return j


def sched_longest(env, state):
    return int(np.argmax(env.time_since))


def sched_maxcov(env, state):
    return int(np.argmax([env.ekf[j].angle_cov_trace for j in range(env.n)]))


def sched_pd_greedy(env, state):
    """Detectability-aware greedy: most-uncertain track weighted by predicted P_d,
    skipping tracks that are essentially undetectable (deep fade / far). A strong,
    fully classical heuristic with no privileged information."""
    best, bj = -1e18, 0
    for j in range(env.n):
        pd, ge = env._pred_pd_ge(j)
        score = env.ekf[j].angle_cov_trace * max(pd, 0.02)
        if score > best:
            best, bj = score, j
    return bj


def sched_oracle(env, state):
    """Privileged near-upper-bound: fair coverage that does not waste looks. Among
    targets that are NOT lost, still RECOVERABLE (true error within a look's reach)
    and DETECTABLE (predicted P_d above a floor), refresh the one neglected longest.
    Using fair coverage (longest-since) rather than greedy worst-first avoids
    starving the rest -- greedy hammering is provably weak in this tight-budget
    regime. Uses true target angles, so it is an upper reference, not deployable."""
    errs = env.track_errors()
    recover = 2.0 * env.hpbw
    cand = [j for j in range(env.n)
            if not env.lost[j] and errs[j] <= recover and env._pred_pd_ge(j)[0] >= 0.2]
    if not cand:
        return int(np.argmax(env.time_since))
    return max(cand, key=lambda j: env.time_since[j])


BASELINES = {
    "Round-robin": sched_rr,
    "Longest-since": sched_longest,
    "Max-covariance": sched_maxcov,
    "P_d-aware greedy": sched_pd_greedy,
    "Oracle (upper bound)": sched_oracle,
}
