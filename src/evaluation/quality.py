"""Objective image-quality measures and tercile stratification.

Definitions (computed after resizing the image so that its width is
``REF_WIDTH`` pixels, preserving aspect ratio, so that the measures are
comparable across sources with different native resolutions):

* FOV mask: pixels whose red channel, after a 5x5 median blur, exceeds
  ``FOV_THRESHOLD`` (out of 255); the largest connected component is kept and
  the mask is eroded by ``ERODE_PX`` pixels to exclude the FOV rim.
* Sharpness: variance of the 3x3 Laplacian of the grey-level image (0-255)
  inside the eroded FOV.
* Illumination: mean luminance Y = 0.299 R + 0.587 G + 0.114 B (0-255) inside
  the FOV.
* Contrast: RMS contrast, the standard deviation of the grey-level image
  scaled to [0, 1] inside the FOV.

Strata: tertile cut-points (33.3 and 66.7 percentiles) are computed on the
*training* split only and then applied unchanged to the test split
(low: x <= q1, medium: q1 < x <= q2, high: x > q2).

CLI (writes one CSV per split with columns image_id, sharpness, illumination,
contrast):
    python -m src.evaluation.quality --manifest data/manifest.csv \
        --root dataset/fused_dataset --out-dir results/quality --splits train test
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd

REF_WIDTH = 1024
FOV_THRESHOLD = 20
ERODE_PX = 10
QUALITY_METRICS = ("sharpness", "illumination", "contrast")
STRATA = ("low", "medium", "high")


def fov_mask(rgb: np.ndarray, threshold: int = FOV_THRESHOLD, erode_px: int = 0) -> np.ndarray:
    import cv2

    red = cv2.medianBlur(np.ascontiguousarray(rgb[..., 0]), 5)
    mask = (red > threshold).astype(np.uint8)
    n, labels, statsc, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n > 1:
        largest = 1 + int(np.argmax(statsc[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8)
    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        mask = cv2.erode(mask, k)
    return mask.astype(bool)


def quality_measures(rgb: np.ndarray, ref_width: int = REF_WIDTH) -> Dict[str, float]:
    """Sharpness, illumination and contrast of an RGB uint8 image (H, W, 3)."""
    import cv2

    h, w = rgb.shape[:2]
    if w != ref_width:
        new_h = int(round(h * ref_width / w))
        interp = cv2.INTER_AREA if w > ref_width else cv2.INTER_LINEAR
        rgb = cv2.resize(rgb, (ref_width, new_h), interpolation=interp)
    rgbf = rgb.astype(np.float64)
    grey = 0.299 * rgbf[..., 0] + 0.587 * rgbf[..., 1] + 0.114 * rgbf[..., 2]
    mask = fov_mask(rgb)
    inner = fov_mask(rgb, erode_px=ERODE_PX)
    if mask.sum() < 100:
        return {"sharpness": np.nan, "illumination": np.nan, "contrast": np.nan, "fov_fraction": float(mask.mean())}
    if inner.sum() < 100:
        inner = mask
    lap = cv2.Laplacian(grey, cv2.CV_64F, ksize=1)
    return {
        "sharpness": float(lap[inner].var()),
        "illumination": float(grey[mask].mean()),
        "contrast": float((grey[mask] / 255.0).std()),
        "fov_fraction": float(mask.mean()),
    }


def quality_from_file(path) -> Dict[str, float]:
    import cv2

    # np.fromfile + imdecode: unicode-safe paths on Windows (cv2.imread is not)
    bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return quality_measures(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def tercile_thresholds(train_df: pd.DataFrame, metrics: Sequence[str] = QUALITY_METRICS) -> Dict[str, tuple]:
    """Tertile cut-points per metric computed on the training split only."""
    out = {}
    for m in metrics:
        v = train_df[m].dropna().to_numpy()
        if len(v) == 0:
            raise ValueError(f"no training values for {m}")
        out[m] = (float(np.quantile(v, 1 / 3)), float(np.quantile(v, 2 / 3)))
    return out


def assign_strata(df: pd.DataFrame, thresholds: Dict[str, tuple]) -> pd.DataFrame:
    """Adds ``<metric>_stratum`` columns (low/medium/high) using fixed cut-points."""
    df = df.copy()
    for m, (q1, q2) in thresholds.items():
        v = df[m].to_numpy(dtype=float)
        s = np.where(v <= q1, "low", np.where(v <= q2, "medium", "high")).astype(object)
        s[np.isnan(v)] = None
        df[f"{m}_stratum"] = s
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--root", required=True, help="directory that rel_path is relative to")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    args = ap.parse_args(argv)
    man = pd.read_csv(args.manifest)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)
    for split in args.splits:
        rows = []
        sub = man[man["split"] == split]
        for i, r in enumerate(sub.itertuples(index=False)):
            q = quality_from_file(root / r.rel_path)
            rows.append({"image_id": r.image_id, **q})
            if (i + 1) % 500 == 0:
                print(f"[{split}] {i + 1}/{len(sub)}")
        pd.DataFrame(rows).to_csv(out_dir / f"quality_{split}.csv", index=False)
        print(f"wrote {out_dir / f'quality_{split}.csv'} ({len(rows)} images)")


if __name__ == "__main__":
    main()
