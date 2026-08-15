"""Train a PPO beam-scheduling policy on the multi-target environment.

Discrete action = which of N targets to illuminate next. Shared UV-Kalman bank
does estimation; the policy only decides the schedule. Goal: beat the best
classical heuristic (round-robin) and approach the privileged oracle.
"""
import os, sys, argparse
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

from src.environment.multi_target_env import (
    make_scheduling_env, make_varn_env, MultiTargetSchedulingEnv,
    MultiTargetSchedulingEnvVarN)
from src.agents.set_attention_policy import SetAttentionPolicy


class TrackHeldCallback(BaseCallback):
    """Logs mean targets-held and tracks the best policy by that metric."""
    def __init__(self, n_targets, save_path, env_factory=make_scheduling_env,
                 eval_every=50000, n_eval=20, verbose=1):
        super().__init__(verbose)
        self.n_targets = n_targets
        self.save_path = save_path
        self.env_factory = env_factory
        self.eval_every = eval_every
        self.n_eval = n_eval
        self.best = -1.0
        self._last = 0

    def _evaluate(self):
        env = self.env_factory()
        held = []
        for s in range(2000, 2000 + self.n_eval):
            obs, _ = env.reset(seed=s)
            na = getattr(env, "active", env.n)
            ep = []; done = trunc = False
            while not (done or trunc):
                a, _ = self.model.predict(obs, deterministic=True)
                obs, r, done, trunc, info = env.step(int(a))
                ep.append(info["in_track_frac"])
            held.append(np.mean(ep) * na)        # avg targets held (mixed N for var-N)
        return float(np.mean(held))

    def _on_step(self):
        if self.num_timesteps - self._last >= self.eval_every:
            self._last = self.num_timesteps
            m = self._evaluate()
            self.logger.record("eval/targets_held", m)
            if self.verbose:
                print(f"[eval @ {self.num_timesteps}] mean targets held = {m:.2f}/{self.n_targets}")
            if m > self.best:
                self.best = m
                os.makedirs(self.save_path, exist_ok=True)
                self.model.save(os.path.join(self.save_path, "best_by_held"))
                if self.verbose:
                    print(f"   new best -> saved ({m:.2f})")
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--targets", type=int, default=8)
    p.add_argument("--n_envs", type=int, default=24)
    p.add_argument("--timesteps", type=int, default=6_000_000)
    p.add_argument("--policy", choices=["mlp", "setattn"], default="mlp")
    p.add_argument("--varn", action="store_true", help="variable-N training (padded + masked)")
    p.add_argument("--max_targets", type=int, default=12)
    p.add_argument("--min_targets", type=int, default=4)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--lr", type=float, default=None, help="override learning rate")
    p.add_argument("--ent", type=float, default=None, help="override entropy coef")
    p.add_argument("--logdir", type=str, default="logs_scheduler")
    p.add_argument("--modeldir", type=str, default="models_scheduler")
    args = p.parse_args()

    os.makedirs(args.logdir, exist_ok=True)
    os.makedirs(args.modeldir, exist_ok=True)

    if args.varn:
        env = make_vec_env(
            make_varn_env, n_envs=args.n_envs,
            env_kwargs=dict(max_targets=args.max_targets, min_targets=args.min_targets),
            vec_env_cls=SubprocVecEnv,
        )
        eval_factory = lambda: make_varn_env(max_targets=args.max_targets, min_targets=args.min_targets)
        policy_cls = SetAttentionPolicy
        policy_kwargs = dict(n_targets=args.max_targets, n_feat=MultiTargetSchedulingEnvVarN.N_FEAT_V,
                             d_model=64, n_heads=4, n_layers=2, masked=True)
        lr, ent_coef = 5e-4, 0.005
    else:
        env = make_vec_env(
            make_scheduling_env, n_envs=args.n_envs,
            env_kwargs=dict(n_targets=args.targets),
            vec_env_cls=SubprocVecEnv,
        )
        eval_factory = make_scheduling_env
        if args.policy == "setattn":
            policy_cls = SetAttentionPolicy
            policy_kwargs = dict(n_targets=args.targets, n_feat=MultiTargetSchedulingEnv.N_FEAT,
                                 d_model=64, n_heads=4, n_layers=2)
            lr, ent_coef = 5e-4, 0.005   # faster warmup, less entropy pin for the equivariant head
        else:
            policy_cls = "MlpPolicy"
            policy_kwargs = dict(net_arch=[256, 256])
            lr, ent_coef = 3e-4, 0.01

    if args.lr is not None:
        lr = args.lr
    if args.ent is not None:
        ent_coef = args.ent

    model = PPO(
        policy_cls, env,
        learning_rate=lr,
        n_steps=512, batch_size=2048, n_epochs=10,
        gamma=0.995, gae_lambda=0.95,
        ent_coef=ent_coef, clip_range=0.2,
        policy_kwargs=policy_kwargs,
        tensorboard_log=args.logdir, verbose=1, device=args.device,
    )
    print(f"Policy: {args.policy} on {args.device} (lr={lr}, ent={ent_coef})")

    held_cb = TrackHeldCallback(args.targets, args.modeldir, env_factory=eval_factory,
                                eval_every=100000)
    ckpt_cb = CheckpointCallback(save_freq=max(200000 // args.n_envs, 1),
                                 save_path=os.path.join(args.logdir, "checkpoints"),
                                 name_prefix="ppo_sched")
    print(f"Training PPO scheduler: N={args.targets}, {args.n_envs} envs, "
          f"{args.timesteps:,} steps")
    model.learn(total_timesteps=args.timesteps, callback=[held_cb, ckpt_cb])
    model.save(os.path.join(args.modeldir, "ppo_sched_final"))
    print(f"Saved -> {args.modeldir}/ppo_sched_final  (best -> best_by_held)")


if __name__ == "__main__":
    main()
