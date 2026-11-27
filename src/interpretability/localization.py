"""Localisation of saliency maps against pixel-level reference masks.

Pre-specified protocol: results/localization_idrid/PROTOCOL.md.

All metrics are computed inside an evaluation region (the field of view, FOV):

* ``auroc``   pixel-level AUROC of the saliency map for the mask (Mann-Whitney
              statistic with mid-ranks for ties; chance = 0.5);
* ``energy``  (share of saliency mass on the mask) / (mask area share);
              chance = 1, >1 means the map concentrates on the mask;
* ``pointing`` 1 if the saliency maximum lies within ``tol_px`` of the mask
              (fraction of tied maxima that do, so a constant map scores the
              dilated-mask area share);
* ``iou10``   IoU between exactly the top-``top_percent`` % saliency pixels of the
              region (ties at the cut broken at random with a fixed seed) and the mask.

Maps are min-max normalised inside the region before scoring (``normalize_in``).
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np
from scipy.stats import rankdata


def downsample_mask(mask: np.ndarray, bbox, size_hw) -> np.ndarray:
    """Crop a full-resolution binary mask to ``bbox`` = (x0, y0, x1, y1) and resize
    it to (H, W) *inclusively*: an output pixel is positive when any source pixel it
    covers is positive (area interpolation of the 0/1 mask > 0). Small structures
    (microaneurysms) are kept; the lesion area is therefore slightly inflated and
    depends on the output resolution (always report it at data.image_size)."""
    x0, y0, x1, y1 = bbox
    m = (np.asarray(mask)[y0:y1, x0:x1] > 0).astype(np.float32)
    h, w = int(size_hw[0]), int(size_hw[1])
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA) > 0


def normalize01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    rng = x.max() - x.min()
    return (x - x.min()) / rng if rng > 0 else np.zeros_like(x)


def normalize_in(x: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Min-max normalisation using the values inside ``region`` only (clipped to [0, 1])."""
    x = np.asarray(x, dtype=np.float64)
    v = x[np.asarray(region, dtype=bool)]
    lo, hi = (v.min(), v.max()) if v.size else (0.0, 0.0)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0) if hi > lo else np.zeros_like(x)


def pixel_auroc(score: np.ndarray, label: np.ndarray) -> float:
    label = np.asarray(label, dtype=bool).ravel()
    score = np.asarray(score, dtype=np.float64).ravel()
    n1 = int(label.sum())
    n0 = label.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)  # mid-ranks: ties count 1/2
    return float((r[label].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def localization_metrics(sal: np.ndarray, mask: np.ndarray, region: np.ndarray,
                         tol_px: int = 15, top_percent: float = 10.0) -> Dict[str, float]:
    sal = np.asarray(sal, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    region = np.asarray(region, dtype=bool)
    s, y = sal[region], mask[region]
    nan = {"auroc": np.nan, "energy": np.nan, "pointing": np.nan, "iou10": np.nan, "area": float(y.mean()) if y.size else np.nan}
    if y.size == 0 or y.sum() == 0 or y.all():
        return nan
    out = {"area": float(y.mean()), "auroc": pixel_auroc(s, y)}
    total = s.sum()
    out["energy"] = float((s[y].sum() / total) / y.mean()) if total > 0 else np.nan
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol_px + 1, 2 * tol_px + 1))
    dil = cv2.dilate(mask.astype(np.uint8), k).astype(bool)[region]
    peak = s >= s.max() - 1e-12
    out["pointing"] = float(dil[peak].mean())
    k_top = max(1, int(np.ceil(top_percent / 100.0 * s.size)))
    top = np.zeros(s.size, bool)
    tie = np.random.default_rng(0).random(s.size)  # ties at the cut broken at random (fixed seed): no positional bias
    top[np.lexsort((tie, -s))[:k_top]] = True
    union = np.logical_or(top, y).sum()
    out["iou10"] = float(np.logical_and(top, y).sum() / union) if union else np.nan
    return out


def pearson_in(a: np.ndarray, b: np.ndarray, region: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64)[region]
    z = np.asarray(b, dtype=np.float64)[region]
    if x.std() == 0 or z.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, z)[0, 1])


def mask_centroid(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return float("nan"), float("nan")
    return float(xs.mean()), float(ys.mean())
