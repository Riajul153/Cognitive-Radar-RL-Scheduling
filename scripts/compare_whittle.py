"""Compare the learned scheduler against the Whittle / marginal-productivity index
and the simpler heuristics + oracle, over 100 held-out episodes (N=8, 95% CI)."""
import os, sys, json, math
import numpy as np, torch as th

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stable_baselines3 import PPO
from src.agents.set_attention_policy import SetAttentionPolicy
from src.agents.whittle_scheduler import sched_whittle, sched_whittle_null
from src.environment.multi_target_env import (
    make_scheduling_env, sched_round_robin, sched_max_cov, sched_oracle)

model = PPO.load(os.path.join(ROOT, "models_scheduler_sa", "best_by_held.zip"), device="cpu")
pol = model.policy
N, EP = 8, 100
seeds = list(range(5000, 5000 + EP))


def run(fn, is_model):
    held, err, lost = [], [], []
    for s in seeds:
        env = make_scheduling_env(n_targets=N)
        obs, _ = env.reset(seed=s); st = {}; g, e = [], []; last = None
        done = trunc = False
        while not (done or trunc):
            if is_model:
                with th.no_grad():
                    a = int(pol._predict(th.as_tensor(obs[None], dtype=th.float32), deterministic=True)[0])
            else:
                a = fn(env, obs, st)
            obs, r, done, trunc, info = env.step(a)
            g.append(info["in_track_frac"]); e.append(info["mean_error_deg"]); last = info
        held.append(np.mean(g) * N); err.append(np.mean(e)); lost.append(last["n_lost"])
    h = np.array(held)
    return dict(held=float(h.mean()), ci=float(1.96 * h.std() / math.sqrt(EP)),
                err=float(np.mean(err)), lost=float(np.mean(lost)))


policies = [
    ("Round-robin", sched_round_robin, False),
    ("Max-covariance", sched_max_cov, False),
    ("Whittle index", sched_whittle, False),
    ("Whittle index (null-aware/MPI)", sched_whittle_null, False),
    ("Set-attention (ours)", None, True),
    ("Oracle (upper bound)", sched_oracle, False),
]

print(f"=== Scheduler comparison incl. Whittle/MPI (N={N}, {EP} episodes, 95% CI) ===")
print(f"{'policy':>32} | {'held':>14} | {'err':>6} | {'lost':>5}")
print("-" * 70)
results = {}
for name, fn, is_model in policies:
    r = run(fn, is_model)
    results[name] = r
    print(f"{name:>32} | {r['held']:>6.2f} +/- {r['ci']:<4.2f} | {r['err']:>5.1f} | {r['lost']:>5.2f}")
json.dump(results, open(os.path.join(ROOT, "logs_classical", "whittle_comparison.json"), "w"), indent=2)
print("\nsaved whittle_comparison.json")
