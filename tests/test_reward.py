"""Unit tests for HPBW-scaled, lock-prioritized reward shaping."""

from __future__ import annotations

import unittest
import numpy as np

from src.utils.reward import RewardComputer, RewardWeights


# Approximate HPBW for an 8x8 UPA at λ/2 spacing: 0.886 / (8 * 0.5) ≈ 0.2215 rad ≈ 12.7°
DEFAULT_HPBW_RAD = 0.2215


class TestRewardComputer(unittest.TestCase):
    def setUp(self):
        self.rc = RewardComputer(
            hpbw_rad=DEFAULT_HPBW_RAD,
            weights=RewardWeights(),
            lock_min_gain=0.85,
            lock_max_error_deg=5.0,
        )
        self.phases = np.zeros(64)

    def test_locked_beats_unlocked(self):
        """Locked tracking must yield substantially higher reward than poor tracking."""
        self.rc.reset()
        r_bad, _ = self.rc.compute(0.05, np.radians(25.0), self.phases)
        self.rc.reset()
        r_good, info = self.rc.compute(0.98, np.radians(0.5), self.phases)
        self.assertTrue(info.tracking_locked)
        self.assertGreater(r_good, r_bad + 0.5)

    def test_sustained_lock_increases_reward(self):
        """Streak bonus should grow while lock is maintained."""
        self.rc.reset()
        r1, _ = self.rc.compute(0.95, np.radians(1.0), self.phases)
        r2, _ = self.rc.compute(0.95, np.radians(1.0), self.phases)
        r3, _ = self.rc.compute(0.95, np.radians(1.0), self.phases)
        self.assertGreater(r3, r1)
        self.assertGreaterEqual(r2, r1)

    def test_reward_is_clipped(self):
        self.rc.reset()
        r, _ = self.rc.compute(1.0, 0.0, self.phases)
        lo, hi = self.rc.get_reward_range()
        self.assertGreaterEqual(r, lo)
        self.assertLessEqual(r, hi)

    def test_no_alive_bonus_hack(self):
        """Poor tracking should not produce positive reward from survival alone."""
        self.rc.reset()
        r, info = self.rc.compute(0.02, np.radians(30.0), self.phases)
        self.assertFalse(info.tracking_locked)
        self.assertLess(r, 0.0)

    def test_hpbw_scaling_small_error(self):
        """Error well within HPBW should produce small penalty."""
        self.rc.reset()
        small_error = DEFAULT_HPBW_RAD * 0.25  # ¼ of beamwidth
        _, info = self.rc.compute(0.95, small_error, self.phases)
        # With Gaussian shaping: 1 - exp(-(0.25)^2) ≈ 0.0606
        self.assertLess(info.error_penalty, 0.1)

    def test_hpbw_scaling_large_error(self):
        """Error >> HPBW should produce saturated (near-max) penalty."""
        self.rc.reset()
        large_error = DEFAULT_HPBW_RAD * 5.0  # 5× beamwidth
        _, info = self.rc.compute(0.1, large_error, self.phases)
        # With Gaussian shaping: 1 - exp(-(5)^2) ≈ 1.0
        max_penalty = self.rc.weights.error_penalty
        self.assertAlmostEqual(info.error_penalty, max_penalty, places=2)

    def test_batch_reward_uses_hpbw(self):
        """Vectorized batch reward should use the same HPBW scaling."""
        gains = np.array([0.95, 0.1])
        errors = np.array([DEFAULT_HPBW_RAD * 0.1, DEFAULT_HPBW_RAD * 5.0])
        rewards = self.rc.compute_batch(gains, errors)
        self.assertEqual(rewards.shape, (2,))
        # Good tracking should get higher reward than bad tracking
        self.assertGreater(rewards[0], rewards[1])


if __name__ == "__main__":
    unittest.main()
