"""Building blocks of the synthetic anatomical prior.

All maps are numpy float32 arrays of shape (H, W): rows = image height (y),
columns = image width (x). Coordinates are always passed as (cx, cy) in pixels.
"""

from __future__ import annotations

import numpy as np


def normalize_map(m: np.ndarray) -> np.ndarray:
    """Min-max normalise to [0, 1]. A constant map becomes all ones."""
    m = np.asarray(m, dtype=np.float32)
    lo, hi = float(m.min()), float(m.max())
    if hi - lo <= 1e-12:
        return np.ones_like(m, dtype=np.float32)
    return ((m - lo) / (hi - lo)).astype(np.float32)


def _grid(height: int, width: int):
    x = np.arange(width, dtype=np.float32)
    y = np.arange(height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)  # both (H, W)
    return xx, yy


def gaussian_2d(height: int, width: int, cx: float, cy: float, sigma: float) -> np.ndarray:
    """Isotropic 2D Gaussian with peak 1 at (cx, cy). Shape (H, W)."""
    xx, yy = _grid(height, width)
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))
    return g.astype(np.float32)


def vascular_pattern(
    height: int,
    width: int,
    cx: float,
    cy: float,
    num_branches: int = 8,
    radial_sigma: float = 512.0,
    angular_width: float = 0.1,
) -> np.ndarray:
    """Simplified vessel tree: ``num_branches`` radial rays emanating from (cx, cy).

    Each ray k has angle 2*pi*k/num_branches; its intensity is a Gaussian in the
    angular distance (width ``angular_width`` rad) times a Gaussian radial decay
    (``radial_sigma`` px) measured from the disc centre. Normalised to [0, 1].
    """
    xx, yy = _grid(height, width)
    angles = np.arctan2(yy - cy, xx - cx)
    distances = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)  # (x - cx, y - cy): fixed swap
    radial = np.exp(-(distances**2) / (2.0 * radial_sigma**2))
    out = np.zeros_like(xx)
    for k in range(num_branches):
        offset = 2.0 * np.pi * k / num_branches
        diff = np.abs(np.angle(np.exp(1j * (angles - offset))))  # wrapped to [0, pi]
        out += np.exp(-(diff**2) / (angular_width**2)) * radial
    return normalize_map(out)


def combine_anatomical_priors(
    macula: np.ndarray, disc: np.ndarray, vessels: np.ndarray,
    w_disc: float = 0.8, w_vessels: float = 0.6,
) -> np.ndarray:
    """P = normalize(P_macula + w_disc * P_disc + w_vessels * P_vessels)."""
    return normalize_map(macula + w_disc * disc + w_vessels * vessels)
