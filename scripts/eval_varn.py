"""Evaluate the variable-N (masked) Set-Attention policy across target counts.

ONE policy trained on a random number of targets per episode (4..12) is tested at
each fixed count N in {4,6,8,10,12}, against round-robin and the oracle on the
same padded environment. This is the robustness-across-N result that a fixed-N
policy cannot produce.
"""
import os, sys, json
import numpy as np, torch as th

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stable_baselines3 import PPO
from src.agents.set_attention_policy import SetAttentionPolicy
from src.environment.multi_target_env import (
    make_varn_env, sched_round_robin, sched_oracle)

from src.environment.multi_target_env import make_scheduling_env

varn = PPO.load(os.path.join(ROOT, "models_scheduler_varn", "best_by_held.zip"), device="cpu")
fixed = PPO.load(os.path.join(ROOT, "models_scheduler_sa", "best_by_held.zip"), device="cpu")
COUNTS = [4, 6, 8, 10, 12]
seeds = list(range(8000, 8050))


def run_varn(n):                                  # variable-N policy on padded env
    held = []
    for s in seeds:
        env = make_varn_env(max_targets=12, min_targets=4)
        env.reset(seed=s); env.active = n; obs = env._get_obs()
        ep = []; done = trunc = False
        while not (done or trunc):
            with th.no_grad():
                a = int(varn.policy._predict(th.as_tensor(obs[None], dtype=th.float32), deterministic=True)[0])
            obs, r, done, trunc, info = env.step(a); ep.append(info["in_track_frac"])
        held.append(np.mean(ep) * n)
    return float(np.mean(held)), float(np.std(held))


def run_fixed_or_heur(n, scheduler, is_model):    # fixed-N policy / heuristics on fixed env
    held = []
    for s in seeds:
        env = make_scheduling_env(n_targets=n)
        obs, _ = env.reset(seed=s); st = {}; ep = []; done = trunc = False
        while not (done or trunc):
            if is_model:
                with th.no_grad():
                    a = int(fixed.policy._predict(th.as_tensor(obs[None], dtype=th.float32), deterministic=True)[0])
            else:
                a = scheduler(env, obs, st)
            obs, r, done, trunc, info = env.step(a); ep.append(info["in_track_frac"])
        held.append(np.mean(ep) * n)
    return float(np.mean(held)), float(np.std(held))


data = {}
print(f"{'N':>4} | {'var-N':>14} | {'fixed-N(8)':>12} | {'round-robin':>12} | {'oracle':>10}")
print("-" * 64)
for n in COUNTS:
    vh, vs = run_varn(n)
    fh, _ = run_fixed_or_heur(n, fixed, True)
    rr, _ = run_fixed_or_heur(n, sched_round_robin, False)
    orc, _ = run_fixed_or_heur(n, sched_oracle, False)
    data[str(n)] = dict(varn=vh, varn_std=vs, fixed=fh, round_robin=rr, oracle=orc)
    print(f"{n:>4} | {vh:>6.2f}+/-{vs:<5.2f} | {fh:>12.2f} | {rr:>12.2f} | {orc:>10.2f}")
json.dump(data, open(os.path.join(ROOT, "logs_classical", "varn_generalization.json"), "w"), indent=2)
print("saved varn_generalization.json")
