"""Unit tests for the Singer maneuvering target dynamics model."""

from __future__ import annotations

import unittest
import numpy as np

from src.target.dynamics import AerialTarget


class TestTargetDynamics(unittest.TestCase):
    """Test suite to verify kinematic updates and boundary limits of AerialTarget."""

    def setUp(self):
        self.dt = 0.01  # 10ms
        self.target = AerialTarget(
            max_speed=300.0,
            max_acceleration=50.0,
            acceleration_std=30.0,
            correlation_time=2.0,
            initial_range_min=5000.0,
            initial_range_max=10000.0,
            altitude_min=1000.0,
            altitude_max=8000.0,
            azimuth_range_deg=90.0,
            elevation_range_deg=45.0,
            dt=self.dt,
            rng_seed=42,
        )

    def test_initialization(self):
        """Verifies target resets within defined bounds."""
        state = self.target.reset()
        
        # Verify shape
        self.assertEqual(len(state), 9)

        # Verify range
        x, y, z = state[0:3]
        r = np.linalg.norm([x, y, z])
        self.assertTrue(5000.0 <= r <= 10000.0)

        # Verify altitude
        self.assertTrue(1000.0 <= z <= 8000.0)

        # Verify initial velocity magnitude
        speed = np.linalg.norm(state[3:6])
        self.assertTrue(0.3 * 300.0 <= speed <= 0.7 * 300.0)

        # Initial acceleration should be zero
        np.testing.assert_array_equal(state[6:9], np.zeros(3))

    def test_step_kinematics(self):
        """Checks if step propagation changes state and updates angles."""
        state_init = self.target.state.copy()
        
        # Take a step
        state_next = self.target.step()

        # Pos must update
        self.assertFalse(np.array_equal(state_init[0:3], state_next[0:3]))
        
        # Stochastic acceleration must activate (no longer zero)
        self.assertFalse(np.array_equal(state_next[6:9], np.zeros(3)))

    def test_boundary_handling_altitude(self):
        """Verifies that altitude boundaries trigger correct reflections and damping."""
        # Force state to go below minimum altitude
        self.target.reset()
        self.target.state[2] = 950.0  # below 1000m min
        self.target.state[5] = -100.0 # moving down
        self.target.state[8] = -20.0  # accelerating down

        self.target.step()
        
        # Must reflect back above 1000m
        self.assertTrue(self.target.state[2] >= 1000.0)
        # Velocity must flip to positive
        self.assertTrue(self.target.state[5] >= 0.0)
        # Acceleration must flip to positive
        self.assertTrue(self.target.state[8] >= 0.0)

    def test_speed_limit(self):
        """Checks that speeds are clipped to max_speed."""
        self.target.reset()
        # Set speed way above limit (max_speed is 300)
        self.target.state[3:6] = [400.0, 400.0, 400.0]
        
        self.target.step()
        
        speed = np.linalg.norm(self.target.state[3:6])
        self.assertLessEqual(speed, 300.0 + 1e-5)


if __name__ == "__main__":
    unittest.main()
