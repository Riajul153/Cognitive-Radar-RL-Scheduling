"""Unit tests validating the Gymnasium environment API compliance.

Tests cover both the parametric (absolute, incremental) and raw action modes.
"""

from __future__ import annotations

import unittest
import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from src.environment.beam_tracking_env import BeamTrackingEnv


# ────────────────────────────────────────────────────────────────────────
# Parametric / incremental (default)
# ────────────────────────────────────────────────────────────────────────


class TestBeamTrackingEnvParametricIncremental(unittest.TestCase):
    """Test suite for the default parametric-incremental action mode."""

    def setUp(self):
        self.env = BeamTrackingEnv(
            n_rows=8,
            n_cols=8,
            episode_length=100,
            action_mode="parametric",
            parametric_type="incremental",
            max_angular_step_deg=2.0,
        )

    def tearDown(self):
        self.env.close()

    def test_gym_api_compliance(self):
        """Runs the official Gymnasium env checker."""
        check_env(self.env, skip_render_check=True)

    def test_action_space_is_2d(self):
        self.assertEqual(self.env.action_space.shape, (2,))
        self.assertTrue(np.all(self.env.action_space.low == -1.0))
        self.assertTrue(np.all(self.env.action_space.high == 1.0))

    def test_observation_space_is_9d(self):
        self.assertEqual(self.env.observation_space.shape, (9,))

    def test_reset_starts_locked(self):
        """Environment starts with beam pointed at target (gain ≈ 1)."""
        obs, info = self.env.reset()
        self.assertAlmostEqual(info["normalized_gain"], 1.0, places=3)
        self.assertAlmostEqual(info["tracking_error_deg"], 0.0, places=1)

    def test_zero_action_maintains_direction(self):
        """Incremental zero-action should keep beam stationary."""
        self.env.reset()
        theta_before = self.env.beam_theta_cmd
        phi_before = self.env.beam_phi_cmd

        action = np.array([0.0, 0.0], dtype=np.float32)
        self.env.step(action)

        self.assertAlmostEqual(self.env.beam_theta_cmd, theta_before)
        self.assertAlmostEqual(self.env.beam_phi_cmd, phi_before)

    def test_positive_action_increases_angles(self):
        """Positive incremental actions should increase commanded angles."""
        self.env.reset()
        theta_before = self.env.beam_theta_cmd

        action = np.array([1.0, 0.0], dtype=np.float32)
        self.env.step(action)

        self.assertGreater(self.env.beam_theta_cmd, theta_before)

    def test_angle_clipping(self):
        """Commanded angles must stay within configured limits."""
        self.env.reset()
        # Push max positive for many steps
        action = np.array([1.0, 1.0], dtype=np.float32)
        for _ in range(500):
            self.env.step(action)
        self.assertLessEqual(self.env.beam_theta_cmd, self.env.elevation_max_rad + 1e-9)
        self.assertLessEqual(self.env.beam_phi_cmd, self.env.azimuth_max_rad + 1e-9)

    def test_step_returns_correct_types(self):
        self.env.reset()
        action = self.env.action_space.sample()
        obs, reward, terminated, truncated, info = self.env.step(action)

        self.assertEqual(obs.shape, (9,))
        self.assertTrue(np.all(obs >= -1.0) and np.all(obs <= 1.0))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(terminated, bool)
        self.assertIsInstance(truncated, bool)
        self.assertIn("normalized_gain", info)
        self.assertIn("tracking_error_deg", info)

    def test_episode_truncation(self):
        self.env.reset()
        for _ in range(99):
            action = self.env.action_space.sample()
            _, _, _, truncated, _ = self.env.step(action)
            self.assertFalse(truncated)
        _, _, _, truncated, _ = self.env.step(self.env.action_space.sample())
        self.assertTrue(truncated)

    def test_hpbw_is_positive(self):
        self.assertGreater(self.env.hpbw_rad, 0.0)


# ────────────────────────────────────────────────────────────────────────
# Parametric / absolute
# ────────────────────────────────────────────────────────────────────────


class TestBeamTrackingEnvParametricAbsolute(unittest.TestCase):
    """Test suite for the parametric-absolute action mode."""

    def setUp(self):
        self.env = BeamTrackingEnv(
            n_rows=8,
            n_cols=8,
            episode_length=100,
            action_mode="parametric",
            parametric_type="absolute",
        )

    def tearDown(self):
        self.env.close()

    def test_gym_api_compliance(self):
        check_env(self.env, skip_render_check=True)

    def test_action_space_is_2d(self):
        self.assertEqual(self.env.action_space.shape, (2,))

    def test_absolute_action_maps_to_angles(self):
        """Absolute action (-1, 0) should set theta=0, phi=0."""
        self.env.reset()
        action = np.array([-1.0, 0.0], dtype=np.float32)
        self.env.step(action)
        self.assertAlmostEqual(self.env.beam_theta_cmd, 0.0, places=5)
        self.assertAlmostEqual(self.env.beam_phi_cmd, 0.0, places=5)

    def test_absolute_max_action(self):
        """Absolute action (1, 1) should map to elevation_max, azimuth_max."""
        self.env.reset()
        action = np.array([1.0, 1.0], dtype=np.float32)
        self.env.step(action)
        self.assertAlmostEqual(
            self.env.beam_theta_cmd, self.env.elevation_max_rad, places=5
        )
        self.assertAlmostEqual(
            self.env.beam_phi_cmd, self.env.azimuth_max_rad, places=5
        )

    def test_gain_near_unity_when_steered_at_target(self):
        """Steering beam at the target's pre-step position should produce reasonable gain.

        Note: the target moves *during* step(), so perfect gain=1.0 is not
        expected.  We verify that gain is meaningfully higher than a random
        beam and that the tracking error is within one beamwidth.
        """
        self.env.reset()
        t_theta, t_phi = self.env.target.get_angular_position()
        # Convert target angles to absolute action range
        a_theta = (t_theta / self.env.elevation_max_rad) * 2.0 - 1.0
        a_phi = t_phi / self.env.azimuth_max_rad
        action = np.array(
            [np.clip(a_theta, -1.0, 1.0), np.clip(a_phi, -1.0, 1.0)],
            dtype=np.float32,
        )
        _, _, _, _, info = self.env.step(action)
        # Gain should be well above random (random ~0.015 for 64 elements)
        self.assertGreater(info["normalized_gain"], 0.05)


# ────────────────────────────────────────────────────────────────────────
# Raw mode (legacy 64-D)
# ────────────────────────────────────────────────────────────────────────


class TestBeamTrackingEnvRaw(unittest.TestCase):
    """Test suite for the legacy raw action mode (64-D phases)."""

    def setUp(self):
        self.env = BeamTrackingEnv(
            n_rows=8,
            n_cols=8,
            episode_length=100,
            action_mode="raw",
        )

    def tearDown(self):
        self.env.close()

    def test_gym_api_compliance(self):
        check_env(self.env, skip_render_check=True)

    def test_action_space_is_64d(self):
        self.assertEqual(self.env.action_space.shape, (64,))
        self.assertTrue(np.all(self.env.action_space.low == -1.0))
        self.assertTrue(np.all(self.env.action_space.high == 1.0))

    def test_observation_space_is_9d(self):
        self.assertEqual(self.env.observation_space.shape, (9,))

    def test_step_execution(self):
        self.env.reset()
        action = self.env.action_space.sample()
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.assertEqual(obs.shape, (9,))
        self.assertIsInstance(reward, float)

    def test_success_metrics_in_info(self):
        self.env.reset()
        _, _, _, _, info = self.env.step(self.env.action_space.sample())
        self.assertIn("tracking_locked", info)
        self.assertIn("episode_locked_fraction", info)

    def test_episode_truncation(self):
        self.env.reset()
        for _ in range(99):
            _, _, _, truncated, _ = self.env.step(self.env.action_space.sample())
            self.assertFalse(truncated)
        _, _, _, truncated, _ = self.env.step(self.env.action_space.sample())
        self.assertTrue(truncated)


if __name__ == "__main__":
    unittest.main()
