"""Gap analysis for multi-target beam scheduling.

Runs classical heuristic schedulers and a privileged oracle over identical
seeds. If the oracle holds meaningfully more tracks than the best heuristic,
there is room for a learned policy to win -> proceed to DRL. Otherwise the
problem is too easy and difficulty must be increased.
"""
import os, sys, argparse
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from src.environment.multi_target_env import (
    MultiTargetSchedulingEnv,
    sched_round_robin, sched_longest_since, sched_max_cov,
    sched_max_cov_null_aware, sched_smart, sched_oracle,
)

SCHEDULERS = {
    "round-robin": sched_round_robin,
    "max-covariance": sched_max_cov,
    "max-cov null-aware": sched_max_cov_null_aware,
    "smart (null+cov)": sched_smart,
    "ORACLE (upper bound)": sched_oracle,
}


def run(scheduler, env_kwargs, seeds):
    held, lost, merr = [], [], []
    for s in seeds:
        env = MultiTargetSchedulingEnv(**env_kwargs)
        obs, _ = env.reset(seed=s)
        state = {}
        ep_intrack, ep_err = [], []
        done = trunc = False
        while not (done or trunc):
            a = scheduler(env, obs, state)
            obs, r, done, trunc, info = env.step(a)
            ep_intrack.append(info["in_track_frac"])
            ep_err.append(info["mean_error_deg"])
        held.append(np.mean(ep_intrack) * env.n)   # avg # targets in track
        lost.append(info["n_lost"])
        merr.append(np.mean(ep_err))
    return np.mean(held), np.mean(lost), np.mean(merr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--targets", type=int, default=8)
    p.add_argument("--looks", type=int, nargs="+", default=[8, 12, 16])
    p.add_argument("--decisions", type=int, default=150)
    args = p.parse_args()

    hard_targets = dict(
        initial_range_min=3000.0, initial_range_max=8000.0,
        altitude_min=300.0, altitude_max=5000.0,
        max_speed=400.0, max_acceleration=70.0,
        acceleration_std=45.0, correlation_time=1.5,
        azimuth_range_deg=120.0, elevation_range_deg=120.0,
    )
    seeds = list(range(args.episodes))

    for look in args.looks:
        env_kwargs = dict(n_targets=args.targets, look_duration=look,
                          n_decisions=args.decisions, target_config=hard_targets)
        print(f"\n=== N={args.targets}, look={look} substeps "
              f"({look*0.01:.2f}s/decision, revisit gap ~{args.targets*look*0.01:.1f}s), "
              f"{args.episodes} eps ===")
        print(f"{'scheduler':>22} | {'avg in-track':>12} | {'avg lost':>9} | {'mean err':>9}")
        print("-" * 62)
        results = {}
        for name, fn in SCHEDULERS.items():
            h, l, e = run(fn, env_kwargs, seeds)
            results[name] = (h, l, e)
            print(f"{name:>22} | {h:>7.2f}/{args.targets:<4} | {l:>9.2f} | {e:>7.2f} deg")
        best_heur = max(v[0] for k, v in results.items() if "ORACLE" not in k)
        oracle = results["ORACLE (upper bound)"][0]
        gap = oracle - best_heur
        print("-" * 62)
        print(f"best heuristic: {best_heur:.2f} | oracle: {oracle:.2f} | GAP: {gap:.2f} "
              f"targets -> {'PROCEED (room to win)' if gap >= 0.7 else 'gap small'}")


if __name__ == "__main__":
    main()
