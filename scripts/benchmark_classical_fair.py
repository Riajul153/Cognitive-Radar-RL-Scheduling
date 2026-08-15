"""Fair classical-baseline benchmark.

Runs the existing EKF and EKF+MPC agents in the SAME environment that produced
the masked-SAC headline result (FixedRewardDipoleEnv, x-oriented half-wave dipole
element pattern, loaded from config/sac_dipole_masked.yaml), reporting the SAME
three metrics with the SAME definitions:
    - mean realized gain  (info["normalized_gain"] = AF x element-factor)
    - mean tracking error (info["tracking_error_deg"])
    - lock fraction       (info["episode_locked_fraction"], af_gain>=0.85 & err<=5deg)

This makes the EKF / EKF+MPC rows directly comparable to the SAC rows in Table II.
Nothing is re-trained; the SAC numbers come from its own logs.
"""
import os
import sys
import json
import argparse
import numpy as np
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from scripts.train_sac_masked import make_env          # exact masked-SAC env factory
from src.agents.ekf_agent import EKFAgent
from src.agents.ekf_mpc_agent import EKFMPCAgent


def evaluate(agent_name, agent_factory, config, n_episodes, base_seed):
    env = make_env(config)()
    ep_gain, ep_err, ep_lock = [], [], []

    for ep in range(n_episodes):
        seed = base_seed + ep
        obs, info = env.reset(seed=seed)
        agent = agent_factory(env)
        agent.reset()

        gains, errs = [], []
        last_info = info
        done = truncated = False
        while not (done or truncated):
            action = agent.act(obs)
            obs, reward, done, truncated, info = env.step(action)
            gains.append(info["normalized_gain"])
            errs.append(info["tracking_error_deg"])
            last_info = info

        ep_gain.append(float(np.mean(gains)))
        ep_err.append(float(np.mean(errs)))
        ep_lock.append(float(last_info["episode_locked_fraction"]))

        if (ep + 1) % 5 == 0:
            print(f"  [{agent_name}] ep {ep+1}/{n_episodes} | "
                  f"gain {ep_gain[-1]:.3f} | err {ep_err[-1]:.2f} deg | "
                  f"lock {ep_lock[-1]:.2f}")

    result = {
        "agent": agent_name,
        "n_episodes": n_episodes,
        "mean_gain": float(np.mean(ep_gain)),
        "std_gain": float(np.std(ep_gain)),
        "mean_error_deg": float(np.mean(ep_err)),
        "std_error_deg": float(np.std(ep_err)),
        "mean_lock_fraction": float(np.mean(ep_lock)),
        "std_lock_fraction": float(np.std(ep_lock)),
    }
    print(f"--- {agent_name}: gain {result['mean_gain']:.3f}+/-{result['std_gain']:.3f} | "
          f"err {result['mean_error_deg']:.2f}+/-{result['std_error_deg']:.2f} deg | "
          f"lock {result['mean_lock_fraction']:.2f}+/-{result['std_lock_fraction']:.2f}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str,
                        default=os.path.join(PROJECT_ROOT, "config", "sac_dipole_masked.yaml"))
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--out", type=str,
                        default=os.path.join(PROJECT_ROOT, "logs_classical", "results.json"))
    parser.add_argument("--only", type=str, default="both", choices=["ekf", "ekfmpc", "both"])
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    def make_ekf(env):
        return EKFAgent(hpbw_rad=env.hpbw_rad,
                        max_angular_step_rad=env.max_angular_step_rad,
                        dt=env.dt)

    def make_ekfmpc(env):
        return EKFMPCAgent(hpbw_rad=env.hpbw_rad,
                           max_angular_step_rad=env.max_angular_step_rad,
                           dt=env.dt, horizon=args.horizon)

    results = {}
    print(f"=== Fair classical benchmark on FixedRewardDipoleEnv "
          f"({args.episodes} episodes, seed {args.seed}) ===")

    if args.only in ("ekf", "both"):
        print("\n[1] Extended Kalman Filter (greedy proportional steering)")
        results["ekf"] = evaluate("EKF", make_ekf, config, args.episodes, args.seed)

    if args.only in ("ekfmpc", "both"):
        print(f"\n[2] EKF + MPC (receding horizon = {args.horizon} steps)")
        results["ekf_mpc"] = evaluate("EKF+MPC", make_ekfmpc, config, args.episodes, args.seed)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
