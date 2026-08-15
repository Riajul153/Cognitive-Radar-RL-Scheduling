"""Recompute the full held-out scheduling table (Table III) on the current
physics: classical schedulers + learned policies + oracle, 100 held-out episodes
(N=8, 95% CI). Produces logs_classical/table3.json and prints LaTeX-ready rows.

Run after retraining models_scheduler_sa (set-attention), models_scheduler (MLP),
and models_scheduler_mlp_ctrl (MLP, tuned)."""
import os, sys, json, math
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from stable_baselines3 import PPO
from src.agents.set_attention_policy import SetAttentionPolicy  # noqa: F401 (needed for load)
from src.agents.whittle_scheduler import sched_whittle, sched_whittle_null
from src.environment.multi_target_env import (
    make_scheduling_env, sched_round_robin, sched_max_cov, sched_oracle)

N, EP = 8, 100
SEEDS = list(range(5000, 5000 + EP))


def _load(path):
    p = os.path.join(ROOT, path)
    return PPO.load(p, device="cpu") if os.path.exists(p) else None


def run_heuristic(fn):
    held, err, lost = [], [], []
    for s in SEEDS:
        env = make_scheduling_env(n_targets=N)
        obs, _ = env.reset(seed=s); st = {}; g, e = [], []; last = None
        done = trunc = False
        while not (done or trunc):
            obs, r, done, trunc, info = env.step(fn(env, obs, st))
            g.append(info["in_track_frac"]); e.append(info["mean_error_deg"]); last = info
        held.append(np.mean(g) * N); err.append(np.mean(e)); lost.append(last["n_lost"])
    return _stats(held, err, lost)


def run_model(model):
    held, err, lost = [], [], []
    for s in SEEDS:
        env = make_scheduling_env(n_targets=N)
        obs, _ = env.reset(seed=s); g, e = [], []; last = None
        done = trunc = False
        while not (done or trunc):
            a, _ = model.predict(obs, deterministic=True)
            obs, r, done, trunc, info = env.step(int(a))
            g.append(info["in_track_frac"]); e.append(info["mean_error_deg"]); last = info
        held.append(np.mean(g) * N); err.append(np.mean(e)); lost.append(last["n_lost"])
    return _stats(held, err, lost)


def _stats(held, err, lost):
    h = np.array(held)
    return dict(held=float(h.mean()), ci=float(1.96 * h.std() / math.sqrt(len(h))),
                err=float(np.mean(err)), lost=float(np.mean(lost)))


def main():
    m_sa = _load("models_scheduler_sa/best_by_held.zip")
    m_mlp = _load("models_scheduler/best_by_held.zip")
    m_ctrl = _load("models_scheduler_mlp_ctrl/best_by_held.zip")

    rows = []
    rows.append(("Max-covariance (greedy)", run_heuristic(sched_max_cov)))
    rows.append(("Whittle index, null-aware (MPI)", run_heuristic(sched_whittle_null)))
    rows.append(("Whittle index", run_heuristic(sched_whittle)))
    rows.append(("Round-robin", run_heuristic(sched_round_robin)))
    if m_mlp:  rows.append(("MLP-PPO", run_model(m_mlp)))
    if m_ctrl: rows.append(("MLP-PPO (tuned)", run_model(m_ctrl)))
    if m_sa:   rows.append(("Set-attention (ours)", run_model(m_sa)))
    rows.append(("Oracle (upper bound)", run_heuristic(sched_oracle)))

    print(f"\n=== Table III on current physics (N={N}, {EP} ep, 95% CI) ===")
    print(f"{'policy':>32} | {'held':>13} | {'err':>5} | {'lost':>5}")
    print("-" * 70)
    out = {}
    for name, r in rows:
        out[name] = r
        print(f"{name:>32} | {r['held']:>5.2f} +/- {r['ci']:<4.2f} | {r['err']:>5.1f} | {r['lost']:>5.2f}")
    print("\n--- LaTeX rows ---")
    for name, r in rows:
        print(f"{name:32s} & ${r['held']:.2f}\\pm{r['ci']:.2f}$ & ${r['err']:.1f}$ & ${r['lost']:.2f}$\\\\")
    os.makedirs(os.path.join(ROOT, "logs_classical"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "logs_classical", "table3.json"), "w"), indent=2)
    print("\nsaved logs_classical/table3.json")


if __name__ == "__main__":
    main()
