"""Evaluate the learned scheduler vs classical baselines on the COMPLEX scenario
at full difficulty with domain randomization (100 held-out episodes, 95% CI)."""
import os, sys, json, math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stable_baselines3 import PPO
from src.agents.set_attention_policy import SetAttentionPolicy  # noqa: F401
from src.environment.complex_env import make_complex_env
from src.environment.complex_baselines import BASELINES

N, EP = 8, 100
SEEDS = list(range(6000, 6000 + EP))


def _stats(held, err, lost):
    h = np.array(held)
    return dict(held=float(h.mean()), ci=float(1.96*h.std()/math.sqrt(len(h))),
                err=float(np.mean(err)), lost=float(np.mean(lost)))


def run(fn=None, model=None):
    held, err, lost = [], [], []
    for s in SEEDS:
        env = make_complex_env(n_targets=N, difficulty=1.0, randomize=True)
        obs, _ = env.reset(seed=s); st = {}; g, e = [], []; last = None
        done = trunc = False
        while not (done or trunc):
            if model is not None:
                a, _ = model.predict(obs, deterministic=True); a = int(a)
            else:
                a = fn(env, st)
            obs, r, done, trunc, info = env.step(a)
            g.append(info["in_track_frac"]); e.append(info["mean_error_deg"]); last = info
        held.append(np.mean(g)*N); err.append(np.mean(e)); lost.append(last["n_lost"])
    return _stats(held, err, lost)


def main():
    rows = {name: run(fn=fn) for name, fn in BASELINES.items()}
    mlp = os.path.join(ROOT, "models_complex_mlp", "best_by_held.zip")
    if os.path.exists(mlp):
        rows["MLP-PPO (curriculum+DR)"] = run(model=PPO.load(mlp, device="cpu"))
    mp = os.path.join(ROOT, "models_complex_sa", "best_by_held.zip")
    if os.path.exists(mp):
        rows["Set-attention (ours)"] = run(model=PPO.load(mp, device="cpu"))

    order = ["Round-robin", "Longest-since", "Max-covariance", "P_d-aware greedy",
             "MLP-PPO (curriculum+DR)", "Set-attention (ours)", "Oracle (upper bound)"]
    print(f"\n=== COMPLEX scenario (N={N}, {EP} ep, full difficulty + DR, 95% CI) ===")
    print(f"{'policy':>26} | {'held':>13} | {'err':>5} | {'lost':>5}")
    print("-" * 64)
    for name in order:
        if name in rows:
            r = rows[name]
            print(f"{name:>26} | {r['held']:>5.2f} +/- {r['ci']:<4.2f} | {r['err']:>5.1f} | {r['lost']:>5.2f}")
    os.makedirs(os.path.join(ROOT, "logs_classical"), exist_ok=True)
    json.dump(rows, open(os.path.join(ROOT, "logs_classical", "complex_comparison.json"), "w"), indent=2)
    print("\nsaved logs_classical/complex_comparison.json")


if __name__ == "__main__":
    main()
