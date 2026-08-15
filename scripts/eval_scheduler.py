"""Evaluate a trained PPO scheduler against classical heuristics + oracle.

Identical held-out seeds for every policy. Reports mean targets held in track,
mean tracks lost, and mean per-target error.
"""
import os, sys, json, argparse
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from stable_baselines3 import PPO
from src.agents.set_attention_policy import SetAttentionPolicy  # noqa: needed for PPO.load
from src.environment.multi_target_env import (
    make_scheduling_env,
    sched_round_robin, sched_max_cov, sched_max_cov_null_aware,
    sched_smart, sched_oracle,
)

HEURISTICS = {
    "round-robin": sched_round_robin,
    "max-covariance": sched_max_cov,
    "max-cov null-aware": sched_max_cov_null_aware,
    "smart (null+cov)": sched_smart,
    "ORACLE (upper bound)": sched_oracle,
}


def run_policy(fn_or_model, seeds, n_targets, is_model=False):
    held, lost, merr = [], [], []
    for s in seeds:
        env = make_scheduling_env(n_targets=n_targets)
        obs, _ = env.reset(seed=s)
        state = {}; ep_it, ep_e = [], []
        done = trunc = False
        while not (done or trunc):
            if is_model:
                a, _ = fn_or_model.predict(obs, deterministic=True); a = int(a)
            else:
                a = fn_or_model(env, obs, state)
            obs, r, done, trunc, info = env.step(a)
            ep_it.append(info["in_track_frac"]); ep_e.append(info["mean_error_deg"])
        held.append(np.mean(ep_it) * env.n); lost.append(info["n_lost"]); merr.append(np.mean(ep_e))
    return np.mean(held), np.std(held), np.mean(lost), np.mean(merr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="models_scheduler/best_by_held.zip")
    p.add_argument("--targets", type=int, default=8)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=5000)
    p.add_argument("--out", type=str, default="logs_classical/scheduler_comparison.json")
    args = p.parse_args()
    seeds = list(range(args.seed, args.seed + args.episodes))

    print(f"=== Scheduler comparison, N={args.targets}, {args.episodes} held-out eps ===")
    print(f"{'policy':>24} | {'targets held':>14} | {'lost':>6} | {'err':>7}")
    print("-" * 60)
    results = {}

    if os.path.exists(args.model):
        model = PPO.load(args.model, device="cpu")
        h, sd, l, e = run_policy(model, seeds, args.targets, is_model=True)
        results["PPO (learned)"] = dict(held=h, std=sd, lost=l, err=e)
        print(f"{'PPO (learned)':>24} | {h:>6.2f}+/-{sd:<5.2f}/{args.targets} | {l:>6.2f} | {e:>5.2f}d")
    else:
        print(f"  (model not found: {args.model})")

    for name, fn in HEURISTICS.items():
        h, sd, l, e = run_policy(fn, seeds, args.targets)
        results[name] = dict(held=h, std=sd, lost=l, err=e)
        print(f"{name:>24} | {h:>6.2f}+/-{sd:<5.2f}/{args.targets} | {l:>6.2f} | {e:>5.2f}d")

    print("-" * 60)
    if "PPO (learned)" in results:
        ppo = results["PPO (learned)"]["held"]
        rr = results["round-robin"]["held"]
        orc = results["ORACLE (upper bound)"]["held"]
        print(f"PPO {ppo:.2f} vs round-robin {rr:.2f} (best heuristic) vs oracle {orc:.2f}")
        print(f"PPO beats round-robin by {ppo-rr:+.2f} targets; "
              f"closes {100*(ppo-rr)/max(orc-rr,1e-9):.0f}% of the heuristic->oracle gap")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
