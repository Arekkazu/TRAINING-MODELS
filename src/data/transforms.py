"""Train-time augmentation (methodology section, revised manuscript).

Applied ONLY to the training split, after FOV crop + resize to ``data.image_size``:
  * rotation U(-8, 8) degrees and isotropic scale U(0.9, 1.1) about the image
    centre (one affine warp, bilinear, zero border). The SAME warp is applied to
    the anatomical prior so that P stays registered with the image;
  * brightness shift U(-0.1, 0.1) in [0, 1] intensity units;
  * additive Gaussian noise with sigma ~ U(0.01, 0.03) in [0, 1] units.
No flips (a horizontal flip would move the optic disc to the other side).
Then per-channel normalisation with the train-only mean/std.

The warp is implemented directly with OpenCV (rather than albumentations) so
that image and prior provably share one transformation matrix and the
behaviour does not depend on the albumentations version.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class AugParams:
    enabled: bool = True
    rotate_limit: float = 8.0
    scale_min: float = 0.9
    scale_max: float = 1.1
    brightness_limit: float = 0.1
    noise_std_min: float = 0.01
    noise_std_max: float = 0.03

    @classmethod
    def from_cfg(cls, cfg) -> "AugParams":
        if cfg is None:
            return cls()
        keys = cls.__dataclass_fields__.keys()
        return cls(**{k: cfg[k] for k in keys if k in cfg})


def affine_matrix(h: int, w: int, angle_deg: float, scale: float) -> np.ndarray:
    return cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)


def warp(arr: np.ndarray, mat: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    return cv2.warpAffine(arr, mat, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


class TrainAugment:
    def __init__(self, params: AugParams):
        self.p = params

    def __call__(self, img01: np.ndarray, prior: np.ndarray, rng: np.random.Generator):
        """img01: float32 [H,W,3] in [0,1]; prior: float32 [H,W]. Returns both."""
        if not self.p.enabled:
            return img01, prior
        h, w = img01.shape[:2]
        angle = rng.uniform(-self.p.rotate_limit, self.p.rotate_limit)
        scale = rng.uniform(self.p.scale_min, self.p.scale_max)
        mat = affine_matrix(h, w, angle, scale)
        img01 = warp(img01, mat)
        prior = warp(prior, mat)
        img01 = img01 + rng.uniform(-self.p.brightness_limit, self.p.brightness_limit)
        sigma = rng.uniform(self.p.noise_std_min, self.p.noise_std_max)
        img01 = img01 + rng.normal(0.0, sigma, size=img01.shape).astype(np.float32)
        return np.clip(img01, 0.0, 1.0).astype(np.float32), prior.astype(np.float32)


def normalize(img01: np.ndarray, mean, std) -> np.ndarray:
    return (img01 - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
