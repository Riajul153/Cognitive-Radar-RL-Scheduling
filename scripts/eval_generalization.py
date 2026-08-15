"""Zero-shot target-count generalization.

The SetAttention policy is trained ONCE on N=8 targets, then evaluated WITHOUT
retraining on N in {5, 8, 12}. The permutation-equivariant, N-agnostic head
makes this possible; a flat-MLP Discrete(N) policy structurally cannot do it.
Round-robin and the oracle (both N-agnostic) are shown for context at each N.
"""
import os, sys, argparse, json
import numpy as np
import torch as th

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from stable_baselines3 import PPO
from src.agents.set_attention_policy import SetAttentionPolicy
from src.environment.multi_target_env import (
    make_scheduling_env, sched_round_robin, sched_oracle)


def run(policy_fn, n_targets, seeds, is_model=False, policy=None):
    held = []
    for s in seeds:
        env = make_scheduling_env(n_targets=n_targets)
        obs, _ = env.reset(seed=s)
        st = {}; ep = []; done = trunc = False
        while not (done or trunc):
            if is_model:
                with th.no_grad():
                    t = th.as_tensor(obs[None], dtype=th.float32)
                    a = int(policy._predict(t, deterministic=True).cpu().numpy()[0])
            else:
                a = policy_fn(env, obs, st)
            obs, r, done, trunc, info = env.step(a)
            ep.append(info["in_track_frac"])
        held.append(np.mean(ep) * n_targets)
    return np.mean(held), np.std(held)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="models_scheduler_sa/best_by_held.zip")
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--seed", type=int, default=6000)
    args = p.parse_args()
    seeds = list(range(args.seed, args.seed + args.episodes))

    model = PPO.load(args.model, device="cpu")
    policy = model.policy

    print(f"=== Zero-shot N-generalization (SetAttention trained on N=8) ===")
    print(f"{'N':>4} | {'SetAttn (held, %)':>22} | {'round-robin':>16} | {'oracle':>14}")
    print("-" * 64)
    data = {}
    for n in [4, 5, 6, 8, 10, 12]:
        sa_h, sa_s = run(None, n, seeds, is_model=True, policy=policy)
        rr_h, _ = run(sched_round_robin, n, seeds)
        or_h, _ = run(sched_oracle, n, seeds)
        data[str(n)] = dict(setattn=sa_h, setattn_std=sa_s, round_robin=rr_h, oracle=or_h)
        print(f"{n:>4} | {sa_h:>6.2f}+/-{sa_s:<4.2f} ({100*sa_h/n:>4.0f}%) | "
              f"{rr_h:>6.2f} ({100*rr_h/n:>3.0f}%) | {or_h:>6.2f} ({100*or_h/n:>3.0f}%)")
    print("-" * 64)
    out = os.path.join(PROJECT_ROOT, "logs_classical", "generalization.json")
    json.dump(data, open(out, "w"), indent=2)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
