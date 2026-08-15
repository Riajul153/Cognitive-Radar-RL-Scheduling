"""Fair comparison on the CORRECTED monopulse sensor (Re->Im discriminant).

Runs, over identical seeds/episodes in FixedRewardDipoleEnv:
  - the trained Outage-Filtered (masked) SAC model  [frame-stacked, no retrain]
  - the trained vanilla dipole SAC model            [optional]
  - the classical UV-EKF monopulse tracker          [no privileged info]

Reports mean realized gain, pointing error, and lock fraction with identical
definitions, and saves results to logs_classical/fixed_sensor.json.
"""
import os, sys, json, argparse
import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from stable_baselines3 import SAC
from scripts.train_sac_masked import make_env
from src.agents.uv_ekf_agent import UVEKFTracker

config = yaml.safe_load(open(os.path.join(PROJECT_ROOT, "config", "sac_dipole_masked.yaml")))
OBS_DIM = 10


def agg(name, per_ep):
    g = np.array([e[0] for e in per_ep]); e = np.array([x[1] for x in per_ep]); l = np.array([x[2] for x in per_ep])
    r = dict(agent=name, n=len(per_ep),
             mean_gain=float(g.mean()), std_gain=float(g.std()),
             mean_error_deg=float(e.mean()), std_error_deg=float(e.std()),
             mean_lock=float(l.mean()), std_lock=float(l.std()))
    print(f"{name:>20}: gain {r['mean_gain']:.3f}+/-{r['std_gain']:.3f} | "
          f"err {r['mean_error_deg']:.2f} deg | lock {r['mean_lock']:.3f}")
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
    return agg("UV-EKF (classical)", per_ep), per_ep


def eval_sac(name, model_path, seeds, n_stack=8):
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
    return agg(name, per_ep), per_ep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--out", type=str, default=os.path.join(PROJECT_ROOT, "logs_classical", "fixed_sensor.json"))
    args = p.parse_args()
    seeds = list(range(args.seed, args.seed + args.episodes))

    masked = os.path.join(PROJECT_ROOT, "models_dipole_masked", "MaskedSAC_final_model.zip")
    vanilla = os.path.join(PROJECT_ROOT, "models_dipole", "SAC_final_model.zip")

    print(f"=== Fair comparison on CORRECTED sensor ({args.episodes} episodes) ===")
    results = {}
    results["masked_sac"], masked_ep = eval_sac("Outage-filtered SAC", masked, seeds)
    if os.path.exists(vanilla):
        try:
            results["vanilla_sac"], _ = eval_sac("Vanilla SAC", vanilla, seeds)
        except Exception as ex:
            print(f"  (vanilla SAC skipped: {ex})")
    results["uv_ekf"], ekf_ep = eval_ekf(seeds)

    # per-seed table to spot element-null episodes (gain ~ 0 for ALL trackers)
    print("\nper-seed gain (masked SAC | UV-EKF):")
    for i, s in enumerate(seeds):
        print(f"  seed {s}: {masked_ep[i][0]:.2f} | {ekf_ep[i][0]:.2f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
