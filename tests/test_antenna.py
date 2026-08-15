"""Unit tests for the phased array antenna simulation module."""

from __future__ import annotations

import unittest
import numpy as np

from src.antenna.array import UniformPlanarArray, SPEED_OF_LIGHT
from src.antenna.beamformer import Beamformer
from src.antenna.steering import (
    cart_to_spherical,
    spherical_to_cart,
    compute_optimal_phases,
    angular_distance,
)


class TestAntennaModules(unittest.TestCase):
    """Test suite verifying mathematical correctness of antenna and steering modules."""

    def setUp(self):
        # Setup an 8x8 UPA at 10 GHz
        self.n_rows = 8
        self.n_cols = 8
        self.freq = 10.0e9
        self.array = UniformPlanarArray(
            n_rows=self.n_rows,
            n_cols=self.n_cols,
            frequency_hz=self.freq,
            element_spacing_wavelengths=0.5,
        )
        self.beamformer = Beamformer(self.array)

    def test_array_geometry(self):
        """Verifies grid dimensions, spacing, and centering coordinates."""
        self.assertEqual(self.array.n_elements, self.n_rows * self.n_cols)
        
        # Grid must be centered at the origin
        positions = self.array.element_positions
        mean_pos = np.mean(positions, axis=0)
        np.testing.assert_array_almost_equal(mean_pos, np.zeros(3))

        # Check physical wavelength and wavenumber
        expected_wavelength = SPEED_OF_LIGHT / self.freq
        self.assertAlmostEqual(self.array.wavelength, expected_wavelength)
        self.assertAlmostEqual(self.array.wavenumber, 2.0 * np.pi / expected_wavelength)

        # Check spacing
        self.assertAlmostEqual(self.array.spacing, 0.5 * expected_wavelength)

    def test_steering_vector_magnitude(self):
        """Verifies that all components of the steering vector have unit magnitude."""
        theta = np.radians(30.0)
        phi = np.radians(45.0)
        v = self.array.get_steering_vector(theta, phi)
        
        self.assertEqual(len(v), self.array.n_elements)
        np.testing.assert_array_almost_equal(np.abs(v), np.ones(self.array.n_elements))

    def test_optimal_conjugate_phasing(self):
        """Verifies that optimal conjugate-phasing produces peak normalized gain (1.0)."""
        target_theta = np.radians(15.0)
        target_phi = np.radians(120.0)

        # Set optimal phase weights
        opt_phases = compute_optimal_phases(self.array, target_theta, target_phi)
        self.beamformer.set_weights(opt_phases)

        # Gain at target must be 1.0 (coherent addition)
        gain = self.beamformer.compute_gain_at_target(target_theta, target_phi)
        self.assertAlmostEqual(gain, 1.0, places=6)

    def test_coordinate_conversions(self):
        """Tests Cartesian to Spherical roundtrips."""
        # Boresight point
        r, theta, phi = cart_to_spherical(0.0, 0.0, 5000.0)
        self.assertAlmostEqual(r, 5000.0)
        self.assertAlmostEqual(theta, 0.0)

        # Off boresight point
        x, y, z = 3000.0, 4000.0, 12000.0
        r, theta, phi = cart_to_spherical(x, y, z)
        rx, ry, rz = spherical_to_cart(r, theta, phi)

        self.assertAlmostEqual(x, rx)
        self.assertAlmostEqual(y, ry)
        self.assertAlmostEqual(z, rz)

    def test_angular_distance(self):
        """Verifies calculation of angular distance on a unit sphere."""
        # Distance to same point must be 0
        dist_self = angular_distance(0.1, 0.5, 0.1, 0.5)
        self.assertAlmostEqual(dist_self, 0.0)

        # 90 degrees offset distance
        dist_ortho = angular_distance(0.0, 0.0, np.pi/2.0, 0.0)
        self.assertAlmostEqual(dist_ortho, np.pi/2.0)

    def test_estimate_beam_direction(self):
        """Tests that estimate_beam_direction recovers steered angles accurately."""
        # Steer to specific angle
        steer_theta = np.radians(20.0)
        steer_phi = np.radians(65.0)
        
        opt_phases = compute_optimal_phases(self.array, steer_theta, steer_phi)
        self.beamformer.set_weights(opt_phases)

        est_theta, est_phi = self.beamformer.estimate_beam_direction()
        
        self.assertAlmostEqual(est_theta, steer_theta, places=5)
        self.assertAlmostEqual(est_phi, steer_phi, places=5)


if __name__ == "__main__":
    unittest.main()
