"""Mutual-coupling model for a uniform planar array.

Real array elements couple: the open-circuit voltage at one element leaks into its
neighbours, distorting the effective array manifold. We model this with a coupling
matrix ``C`` so the *measured* steering vector is ``C @ a_iso``. The radar's
beamformer still assumes the ideal manifold (coupling is not perfectly calibrated
out), so coupling produces realistic pointing/gain errors and a biased, degraded
monopulse -- exactly the kind of hardware non-ideality a robust scheduler must
tolerate.

The surrogate model: nearest-neighbour coupling of magnitude ``c0 = 10^(dB/20)``
that decays as ``d_min / d`` with element separation and carries the free-space
propagation phase ``exp(-j k (d - d_min))``. ``C`` stays diagonally dominant for
moderate coupling (|dB| >~ 10), so it is a small, well-conditioned perturbation of
the identity.
"""
from __future__ import annotations

import numpy as np


def coupling_matrix(element_positions: np.ndarray, wavelength: float,
                    coupling_db: float = -12.0) -> np.ndarray:
    """Builds the N x N mutual-coupling matrix for the given element geometry.

    Args:
        element_positions: (N, 3) element coordinates in metres.
        wavelength: radar wavelength in metres.
        coupling_db: nearest-neighbour coupling level in dB (e.g. -12 dB). More
            negative = weaker coupling; ``-inf`` (or very negative) -> identity.

    Returns:
        Complex (N, N) coupling matrix with unit diagonal.
    """
    pos = np.asarray(element_positions, dtype=float)
    n = pos.shape[0]
    if not np.isfinite(coupling_db) or coupling_db < -60.0:
        return np.eye(n, dtype=complex)

    k = 2.0 * np.pi / wavelength
    c0 = 10.0 ** (coupling_db / 20.0)

    # pairwise distances
    diff = pos[:, None, :] - pos[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    d_min = np.min(dist[dist > 0])

    with np.errstate(divide="ignore", invalid="ignore"):
        mag = c0 * (d_min / dist)                 # ~1/d decay, c0 at nearest neighbour
    mag[~np.isfinite(mag)] = 0.0
    np.fill_diagonal(mag, 0.0)
    phase = np.exp(-1j * k * (dist - d_min))
    C = np.eye(n, dtype=complex) + mag * phase
    return C
