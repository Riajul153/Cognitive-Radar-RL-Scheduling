"""Train the set-attention scheduler on the COMPLEX radar scenario with a
curriculum + domain randomization.

Key ideas for a hard, partially-observed, sim-to-real-bound problem:
  * Curriculum: difficulty ramps 0 -> 1 over the first part of training, so the
    policy first learns to schedule under clean physics, then is hardened against
    clutter, missed detections, low SNR and mutual coupling.
  * Domain randomization: every episode samples its own nuisance physics, so the
    policy cannot overfit a single operating point -- the prerequisite for porting
    to a higher-fidelity simulator (CARLA) later.
  * Permutation-equivariant set-attention over simulator-agnostic belief features.
"""
import os, sys, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from src.environment.complex_env import make_complex_env, ComplexRadarEnv
from src.agents.set_attention_policy import SetAttentionPolicy


class CurriculumCallback(BaseCallback):
    """Linearly ramps env difficulty 0 -> 1 over the first ``warmup`` steps."""
    def __init__(self, warmup, verbose=0):
        super().__init__(verbose)
        self.warmup = max(1, int(warmup))

    def _on_step(self):
        d = min(1.0, self.num_timesteps / self.warmup)
        self.training_env.env_method("set_difficulty", d)
        return True


class HeldEvalCallback(BaseCallback):
    """Evaluates targets-held at FULL difficulty (randomized) and saves the best."""
    def __init__(self, n_targets, save_path, eval_every=100000, n_eval=24, verbose=1):
        super().__init__(verbose)
        self.n_targets = n_targets
        self.save_path = save_path
        self.eval_every = eval_every
        self.n_eval = n_eval
        self.best = -1.0
        self._last = 0

    def _evaluate(self):
        env = make_complex_env(n_targets=self.n_targets, difficulty=1.0, randomize=True)
        held = []
        for s in range(3000, 3000 + self.n_eval):
            obs, _ = env.reset(seed=s); ep = []; done = trunc = False
            while not (done or trunc):
                a, _ = self.model.predict(obs, deterministic=True)
                obs, r, done, trunc, info = env.step(int(a))
                ep.append(info["in_track_frac"])
            held.append(np.mean(ep) * self.n_targets)
        return float(np.mean(held))

    def _on_step(self):
        if self.num_timesteps - self._last >= self.eval_every:
            self._last = self.num_timesteps
            m = self._evaluate()
            self.logger.record("eval/targets_held_hard", m)
            if self.verbose:
                print(f"[eval @ {self.num_timesteps}] held@d=1.0 = {m:.2f}/{self.n_targets}")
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
    p.add_argument("--n_envs", type=int, default=12)
    p.add_argument("--timesteps", type=int, default=4_000_000)
    p.add_argument("--warmup_frac", type=float, default=0.4, help="curriculum warmup fraction")
    p.add_argument("--policy", choices=["setattn", "mlp"], default="setattn")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--modeldir", type=str, default="models_complex_sa")
    p.add_argument("--logdir", type=str, default="logs_complex_sa")
    args = p.parse_args()

    os.makedirs(args.logdir, exist_ok=True); os.makedirs(args.modeldir, exist_ok=True)
    env = make_vec_env(make_complex_env, n_envs=args.n_envs,
                       env_kwargs=dict(n_targets=args.targets, difficulty=0.0, randomize=True),
                       vec_env_cls=SubprocVecEnv)

    if args.policy == "setattn":
        policy_cls = SetAttentionPolicy
        policy_kwargs = dict(n_targets=args.targets, n_feat=ComplexRadarEnv.N_FEAT,
                             d_model=64, n_heads=4, n_layers=2)
    else:
        policy_cls = "MlpPolicy"
        policy_kwargs = dict(net_arch=[256, 256])

    model = PPO(policy_cls, env, learning_rate=args.lr, n_steps=512, batch_size=2048,
                n_epochs=10, gamma=0.99, gae_lambda=0.95, ent_coef=args.ent,
                clip_range=0.2, max_grad_norm=0.5, policy_kwargs=policy_kwargs,
                tensorboard_log=args.logdir, verbose=1, device="cpu")
    print(f"Complex training: policy={args.policy} N={args.targets} envs={args.n_envs} "
          f"steps={args.timesteps:,} warmup={int(args.warmup_frac*args.timesteps):,}")

    cbs = [CurriculumCallback(warmup=args.warmup_frac * args.timesteps),
           HeldEvalCallback(args.targets, args.modeldir, eval_every=200000, n_eval=12),
           CheckpointCallback(save_freq=max(250000 // args.n_envs, 1),
                              save_path=os.path.join(args.logdir, "checkpoints"),
                              name_prefix="ppo_complex")]
    model.learn(total_timesteps=args.timesteps, callback=cbs)
    model.save(os.path.join(args.modeldir, "ppo_complex_final"))
    print(f"Saved -> {args.modeldir}")


if __name__ == "__main__":
    main()
