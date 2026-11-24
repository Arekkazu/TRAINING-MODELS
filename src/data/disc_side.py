"""Optic-disc side detector, version 2 (developed on the v1 annotation set only).

Failure mode of v1 (``split_dataset.estimate_disc_side``): at high confidence it
picked bright FOV rims, reflexes and uneven illumination on the side opposite the
disc. Version 2:

1. downscale to ``work_width`` px, crop to the field of view (FOV);
2. flatten the illumination: green channel divided by a large masked blur
   (background estimate; normalised convolution so the black border does not
   leak in);
3. band-pass at the disc scale (difference of Gaussians, sigma_small /
   sigma_large as fractions of the FOV width) on the flattened image;
4. exclude a rim of ``rim_frac`` of the FOV radius (distance to the FOV centre)
   and keep the central vertical band |y - cy| < band * FOV height;
5. take the best response on each half (left / right of the FOV centre);
   side = the half with the larger maximum;
6. confidence = (best - other) / (|best| + |other|) in [0, 1]: the separation
   between the two candidates (not the horizontal offset used by v1).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


HEURISTIC_VERSION = "v2"


@dataclass(frozen=True)
class DiscParams:
    """Defaults = the configuration selected on the DEVELOPMENT set only
    (data/disc_side_annotations_unblinded_v1.csv; grid of 72 settings, see
    results/disc_validation/PROTOCOL.md)."""
    work_width: int = 256
    fov_threshold: int = 15
    rim_frac: float = 0.12          # excluded outer ring, fraction of the FOV radius
    background_sigma: float = 0.15  # fraction of FOV width
    sigma_small: float = 0.03       # DoG at the disc scale (fractions of FOV width)
    sigma_large: float = 0.08
    band: float = 0.30              # |y - cy| < band * FOV height
    channel: str = "red_green"      # mean of red and green channels


def _masked_blur(img: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    num = cv2.GaussianBlur(img * mask, (0, 0), sigma)
    den = cv2.GaussianBlur(mask, (0, 0), sigma)
    return num / np.maximum(den, 1e-6)


def disc_response(img_rgb: np.ndarray, p: DiscParams = DiscParams()):
    """Returns (response map, valid mask) on the FOV crop at work resolution."""
    h, w = img_rgb.shape[:2]
    scale = p.work_width / float(w)
    small = cv2.resize(img_rgb, (p.work_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    mask = small.max(axis=2) > p.fov_threshold
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None, None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = small[y0:y1, x0:x1].astype(np.float32)
    m = mask[y0:y1, x0:x1].astype(np.float32)
    if p.channel == "red_green":
        chan = 0.5 * crop[:, :, 0] + 0.5 * crop[:, :, 1]
    else:
        chan = crop[:, :, 1]
    fh, fw = chan.shape
    bg = _masked_blur(chan, m, p.background_sigma * fw)
    flat = chan / np.maximum(bg, 1.0)
    flat = flat * m + (1.0 - m) * 1.0  # outside the FOV: neutral value
    dog = _masked_blur(flat, m, p.sigma_small * fw) - _masked_blur(flat, m, p.sigma_large * fw)
    yy, xx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    cy, cx = fh / 2.0, fw / 2.0
    radius = 0.5 * max(fw, fh)
    r = np.sqrt(((xx - cx) / (fw / 2.0)) ** 2 + ((yy - cy) / (fh / 2.0)) ** 2) * radius
    valid = (m > 0) & (r < (1.0 - p.rim_frac) * radius) & (np.abs(yy - cy) < p.band * fh)
    valid &= cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return dog, valid


def estimate_disc_side_v2(img_rgb: np.ndarray, p: DiscParams = DiscParams()) -> tuple[str, float]:
    dog, valid = disc_response(img_rgb, p)
    if dog is None or not valid.any():
        return "right", 0.0
    fw = dog.shape[1]
    left = np.where(valid[:, : fw // 2], dog[:, : fw // 2], -np.inf).max()
    right = np.where(valid[:, fw // 2:], dog[:, fw // 2:], -np.inf).max()
    if not np.isfinite(left):
        return "right", 1.0
    if not np.isfinite(right):
        return "left", 1.0
    side = "right" if right >= left else "left"
    best, other = max(left, right), min(left, right)
    conf = (best - other) / (abs(best) + abs(other) + 1e-9)
    return side, float(np.clip(conf, 0.0, 1.0))
