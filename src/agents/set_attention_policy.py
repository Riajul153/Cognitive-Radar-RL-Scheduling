"""Permutation-equivariant self-attention policy for multi-target beam scheduling.

The N tracks are an unordered SET, and the scheduling decision is relational
(the value of looking at track i depends on every other track). This policy
encodes each track with a SHARED per-track MLP, mixes them with self-attention,
and produces ONE priority logit per track from a SHARED scalar head -> softmax
over tracks. Consequences:

  * permutation-equivariant by construction (relabeling tracks relabels logits);
  * one shared "value-of-a-look" function instead of N entangled output slots;
  * N-agnostic: train on N targets, deploy on any M with no retraining.

Drops into SB3 PPO via `policy=SetAttentionPolicy`. Operates on the same flat
(N*K) observation as the MLP baseline, so any improvement is attributable to the
architecture (and, later, to the physics-informed features/mask ablations).
"""
from __future__ import annotations

import torch as th
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.distributions import CategoricalDistribution


class SetAttentionPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule,
                 n_targets: int = 8, n_feat: int = 7,
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
                 masked: bool = False,
                 **kwargs):
        self.n_targets = int(n_targets)
        self.n_feat = int(n_feat)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.masked = bool(masked)   # last feature per track is a validity flag
        # net_arch is irrelevant (we build our own); silence ortho init.
        kwargs["ortho_init"] = False
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    # ── network construction (replaces the default mlp_extractor/heads) ──────
    def _build(self, lr_schedule) -> None:
        self.encoder = nn.Sequential(
            nn.Linear(self.n_feat, self.d_model), nn.ReLU(),
            nn.Linear(self.d_model, self.d_model), nn.ReLU(),
        )
        self.attn_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=self.d_model, nhead=self.n_heads,
                dim_feedforward=2 * self.d_model, dropout=0.0,
                activation="relu", batch_first=True)
            for _ in range(self.n_layers)
        ])
        self.action_head = nn.Linear(self.d_model, 1)      # SHARED across tracks
        # Larger gain on the shared head so per-track priorities start with
        # enough spread to break the permutation symmetry and get a gradient
        # signal (a near-zero head keeps the equivariant policy pinned at uniform).
        nn.init.orthogonal_(self.action_head.weight, gain=1.0)
        nn.init.zeros_(self.action_head.bias)
        self.value_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model), nn.ReLU(),
            nn.Linear(self.d_model, 1),
        )
        self.action_dist = CategoricalDistribution(self.n_targets)
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    # ── shared forward core (N inferred from the observation: N-agnostic) ─────
    def _encode(self, obs: th.Tensor):
        b = obs.shape[0]
        n = obs.shape[1] // self.n_feat           # infer target count at runtime
        x = obs.reshape(b, n, self.n_feat).float()
        pad = (x[:, :, -1] < 0.5) if self.masked else None   # True = padded slot
        h = self.encoder(x)                       # (B, N, d)
        for layer in self.attn_layers:
            h = layer(h, src_key_padding_mask=pad) if self.masked else layer(h)
        return h, x

    def _logits_values(self, obs: th.Tensor):
        h, x = self._encode(obs)
        logits = self.action_head(h).squeeze(-1)  # (B, N) equivariant priorities
        if self.masked:
            valid = x[:, :, -1] >= 0.5
            logits = logits.masked_fill(~valid, -1e9)         # never pick padding
            vf = valid.float().unsqueeze(-1)
            values = self.value_head((h * vf).sum(1) / vf.sum(1).clamp(min=1.0))
        else:
            values = self.value_head(h.mean(dim=1))           # (B, 1) invariant value
        return logits, values

    @staticmethod
    def _dist(logits: th.Tensor) -> CategoricalDistribution:
        # Categorical over however many tracks are present this step.
        return CategoricalDistribution(int(logits.shape[1])).proba_distribution(
            action_logits=logits)

    # ── SB3 policy API ───────────────────────────────────────────────────────
    def forward(self, obs, deterministic: bool = False):
        logits, values = self._logits_values(obs)
        dist = self._dist(logits)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, values, dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        logits, values = self._logits_values(obs)
        dist = self._dist(logits)
        return values, dist.log_prob(actions), dist.entropy()

    def get_distribution(self, obs):
        logits, _ = self._logits_values(obs)
        return self._dist(logits)

    def predict_values(self, obs):
        _, values = self._logits_values(obs)
        return values

    def _predict(self, obs, deterministic: bool = False):
        logits, _ = self._logits_values(obs)
        return self._dist(logits).get_actions(deterministic=deterministic)
