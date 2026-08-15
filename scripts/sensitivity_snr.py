"""Sensitivity study: scheduling performance vs receiver SNR.

The Set-Attention policy is trained once at SNR = 20 dB; we evaluate it (and the
round-robin heuristic and the oracle) across a range of SNRs by overriding the
monopulse noise floor at test time. Shows the learned scheduler keeps its
advantage as the sensing degrades.
"""
import os, sys, json
import numpy as np, torch as th

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stable_baselines3 import PPO
from src.agents.set_attention_policy import SetAttentionPolicy
from src.environment.multi_target_env import (
    make_scheduling_env, sched_round_robin, sched_oracle)

model = PPO.load(os.path.join(ROOT, "models_scheduler_sa", "best_by_held.zip"), device="cpu")
pol = model.policy
SNRS = [10, 15, 20, 25, 30]
seeds = list(range(7000, 7040))


def set_snr(env, snr_db):
    env.monopulse.snr_db = float(snr_db)
    env.monopulse.snr_linear = 10.0 ** (snr_db / 10.0)


def run(scheduler, snr_db, is_model):
    held = []
    for s in seeds:
        env = make_scheduling_env(n_targets=8)
        set_snr(env, snr_db)
        obs, _ = env.reset(seed=s); st = {}; ep = []
        done = trunc = False
        while not (done or trunc):
            if is_model:
                with th.no_grad():
                    a = int(pol._predict(th.as_tensor(obs[None], dtype=th.float32), deterministic=True)[0])
            else:
                a = scheduler(env, obs, st)
            obs, r, done, trunc, info = env.step(a); ep.append(info["in_track_frac"])
        held.append(np.mean(ep) * env.n)
    return float(np.mean(held)), float(np.std(held))


data = {}
print(f"{'SNR(dB)':>8} | {'set-attn':>14} | {'round-robin':>12} | {'oracle':>10}")
print("-" * 52)
for snr in SNRS:
    sa, sas = run(None, snr, True)
    rr, _ = run(sched_round_robin, snr, False)
    orc, _ = run(sched_oracle, snr, False)
    data[str(snr)] = dict(setattn=sa, setattn_std=sas, round_robin=rr, oracle=orc)
    print(f"{snr:>8} | {sa:>6.2f}+/-{sas:<5.2f} | {rr:>12.2f} | {orc:>10.2f}")
json.dump(data, open(os.path.join(ROOT, "logs_classical", "sensitivity_snr.json"), "w"), indent=2)
print("saved sensitivity_snr.json")
