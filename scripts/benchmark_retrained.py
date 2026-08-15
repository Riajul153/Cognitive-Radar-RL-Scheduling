"""Definitive comparison on the CORRECTED sensor with RETRAINED models.

Evaluates, over identical seeds in FixedRewardDipoleEnv (corrected monopulse):
  - Vanilla SAC retrained on fixed sensor   (final + best)
  - Masked SAC retrained on fixed sensor    (final + best)
  - UV-EKF classical monopulse tracker
All frame-stacked (8) for the SAC models; identical metric definitions.
Saves -> logs_classical/retrained_comparison.json
"""
import os, sys, json, argparse
import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from stable_baselines3 import SAC
from scripts.train_sac_masked import make_env
from src.agents.uv_ekf_agent import UVEKFTracker

config = yaml.safe_load(open(os.path.join(PROJECT_ROOT, "config", "sac_dipole_masked_fixed.yaml")))
OBS_DIM = 10


def summarize(name, per_ep):
    g = np.array([e[0] for e in per_ep]); e = np.array([x[1] for x in per_ep]); l = np.array([x[2] for x in per_ep])
    r = dict(agent=name, n=len(per_ep),
             mean_gain=float(g.mean()), std_gain=float(g.std()),
             mean_error_deg=float(e.mean()), mean_lock=float(l.mean()),
             catastrophic=int((g < 0.2).sum()))
    print(f"{name:>26}: gain {r['mean_gain']:.3f}+/-{r['std_gain']:.3f} | "
          f"err {r['mean_error_deg']:.2f} deg | lock {r['mean_lock']:.3f} | "
          f"fails(<0.2): {r['catastrophic']}/{r['n']}")
    return r


def eval_ekf(seeds):
    per_ep = []
    for s in seeds:
        env = make_env(config)()
        obs, info = env.reset(seed=s)
        ag = UVEKFTracker(env.hpbw_rad, env.max_angular_step_rad, env.dt,
                          elevation_max_rad=env.elevation_max_rad)
        ag.reset()
        g, e = [], []; last = info; done = trunc = False
        while not (done or trunc):
            obs, r, done, trunc, info = env.step(ag.act(obs))
            g.append(info["normalized_gain"]); e.append(info["tracking_error_deg"]); last = info
        per_ep.append((np.mean(g), np.mean(e), last["episode_locked_fraction"]))
    return per_ep


def eval_sac(model_path, seeds, n_stack=8):
    model = SAC.load(model_path, device="cpu")
    per_ep = []
    for s in seeds:
        env = make_env(config)()
        obs, info = env.reset(seed=s)
        stack = np.zeros(OBS_DIM * n_stack, dtype=np.float32)
        stack[-OBS_DIM:] = obs
        g, e = [], []; last = info; done = trunc = False
        while not (done or trunc):
            action, _ = model.predict(stack, deterministic=True)
            obs, r, done, trunc, info = env.step(action)
            stack = np.roll(stack, -OBS_DIM); stack[-OBS_DIM:] = obs
            g.append(info["normalized_gain"]); e.append(info["tracking_error_deg"]); last = info
        per_ep.append((np.mean(g), np.mean(e), last["episode_locked_fraction"]))
    return per_ep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", type=str, default=os.path.join(PROJECT_ROOT, "logs_classical", "retrained_comparison.json"))
    args = p.parse_args()
    seeds = list(range(args.seed, args.seed + args.episodes))

    R = os.path.join
    candidates = {
        "Vanilla SAC (final)":  R(PROJECT_ROOT, "models_dipole_vanilla_fixed", "MaskedSAC_final_model.zip"),
        "Vanilla SAC (best)":   R(PROJECT_ROOT, "models_dipole_vanilla_fixed", "best_model", "best_model.zip"),
        "Masked SAC (final)":   R(PROJECT_ROOT, "models_dipole_masked_fixed", "MaskedSAC_final_model.zip"),
        "Masked SAC (best)":    R(PROJECT_ROOT, "models_dipole_masked_fixed", "best_model", "best_model.zip"),
    }

    print(f"=== Definitive comparison, corrected sensor, {args.episodes} episodes ===")
    results = {}
    for name, path in candidates.items():
        if os.path.exists(path):
            results[name] = summarize(name, eval_sac(path, seeds))
        else:
            print(f"{name:>26}: (missing {path})")
    results["UV-EKF (classical)"] = summarize("UV-EKF (classical)", eval_ekf(seeds))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
