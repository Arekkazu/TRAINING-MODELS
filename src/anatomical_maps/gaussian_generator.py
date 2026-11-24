"""Anatomical prior P(disc_side) and control priors.

Conventions (fixed bugs of the original code):
* Output shape is (H, W) = (image height, image width). The original default
  ``height=1024, width=708`` transposed the prior for 1024(W) x 708(H) images.
* The vessel pattern distance uses (x - cx, y - cy) (the original swapped them).
* Laterality: the optic disc is placed at 0.75*W when it appears on the right of
  the image and at 0.25*W when it appears on the left (instead of always right).
* Sigmas are given as fractions of the image diagonal so the prior is
  resolution independent. Defaults are equivalent to 80 px (macula), 60 px (disc)
  and 512 px (vessel radial decay) at 1024x708.

Prior types:
* ``anatomical``        macula + 0.8*disc + 0.6*vessels, disc on the true side.
* ``mirrored``          same map with the disc on the WRONG side (specificity control).
* ``centered_gaussian`` one generic Gaussian centred in the image.
* ``uniform``           constant map of ones (no spatial information).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .prior_fusion import combine_anatomical_priors, gaussian_2d, vascular_pattern

PRIOR_TYPES = ("anatomical", "centered_gaussian", "uniform", "mirrored")
DISC_SIDES = ("left", "right")

_REF_DIAG = math.hypot(1024.0, 708.0)


@dataclass(frozen=True)
class PriorParams:
    sigma_macula_frac: float = 80.0 / _REF_DIAG
    sigma_disc_frac: float = 60.0 / _REF_DIAG
    vessel_radial_sigma_frac: float = 512.0 / _REF_DIAG
    vessel_branches: int = 8
    vessel_angular_width: float = 0.1
    disc_x_frac: float = 0.75  # disc x position (fraction of W) when on the right
    w_disc: float = 0.8
    w_vessels: float = 0.6
    centered_sigma_frac: float = 0.20

    @classmethod
    def from_cfg(cls, cfg) -> "PriorParams":
        if cfg is None:
            return cls()
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: cfg[k] for k in keys if k in cfg and cfg[k] is not None})


def disc_center(height: int, width: int, disc_side: str, params: PriorParams = PriorParams()):
    if disc_side not in DISC_SIDES:
        raise ValueError(f"disc_side must be one of {DISC_SIDES}, got {disc_side!r}")
    fx = params.disc_x_frac if disc_side == "right" else 1.0 - params.disc_x_frac
    # pixel-centre convention: pixel j covers [j, j+1), so a continuous position
    # u in [0, W] maps to array coordinate u - 0.5 (keeps left/right exact mirrors)
    return fx * width - 0.5, height / 2.0 - 0.5


def anatomical_prior(height: int, width: int, disc_side: str,
                     params: PriorParams = PriorParams()) -> np.ndarray:
    diag = math.hypot(height, width)
    mx, my = width / 2.0 - 0.5, height / 2.0 - 0.5
    dx, dy = disc_center(height, width, disc_side, params)
    p_mac = gaussian_2d(height, width, mx, my, params.sigma_macula_frac * diag)
    p_disc = gaussian_2d(height, width, dx, dy, params.sigma_disc_frac * diag)
    p_ves = vascular_pattern(
        height, width, dx, dy,
        num_branches=params.vessel_branches,
        radial_sigma=params.vessel_radial_sigma_frac * diag,
        angular_width=params.vessel_angular_width,
    )
    return combine_anatomical_priors(p_mac, p_disc, p_ves, params.w_disc, params.w_vessels)


def build_prior(prior_type: str, height: int, width: int, disc_side: str = "right",
                params: PriorParams = PriorParams()) -> np.ndarray:
    """Return the prior map (H, W) float32 in [0, 1] for one image."""
    if prior_type == "anatomical":
        return anatomical_prior(height, width, disc_side, params)
    if prior_type == "mirrored":
        wrong = "left" if disc_side == "right" else "right"
        return anatomical_prior(height, width, wrong, params)
    if prior_type == "centered_gaussian":
        diag = math.hypot(height, width)
        return gaussian_2d(height, width, width / 2.0 - 0.5, height / 2.0 - 0.5,
                           params.centered_sigma_frac * diag)
    if prior_type == "uniform":
        return np.ones((height, width), dtype=np.float32)
    raise ValueError(f"Unknown prior_type {prior_type!r}; expected one of {PRIOR_TYPES}")


class PriorBank:
    """Caches the (at most two) prior maps needed for a given type and size."""

    def __init__(self, prior_type: str, height: int, width: int,
                 params: PriorParams = PriorParams()):
        if prior_type not in PRIOR_TYPES:
            raise ValueError(f"Unknown prior_type {prior_type!r}")
        self.prior_type = prior_type
        self.maps = {s: build_prior(prior_type, height, width, s, params) for s in DISC_SIDES}

    def __call__(self, disc_side: str) -> np.ndarray:
        return self.maps[disc_side]
