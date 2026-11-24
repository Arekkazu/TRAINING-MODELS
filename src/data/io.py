"""Image I/O and field-of-view (FOV) cropping."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image as uint8 RGB (unicode-safe paths on Windows)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_png(path: str | Path, img_rgb: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise IOError(f"Cannot encode {path}")
    buf.tofile(str(path))


def fov_bbox(img_rgb: np.ndarray, threshold: int = 10) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of pixels brighter than ``threshold``."""
    mask = img_rgb.max(axis=2) > threshold
    ys = np.where(mask.any(axis=1))[0]
    xs = np.where(mask.any(axis=0))[0]
    if len(xs) == 0 or len(ys) == 0:
        h, w = img_rgb.shape[:2]
        return 0, 0, w, h
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def crop_and_resize(img_rgb: np.ndarray, size_hw, fov_crop: bool = True,
                    bbox=None, interpolation=cv2.INTER_AREA) -> np.ndarray:
    """Crop to the FOV bounding box (optional) and resize to (H, W)."""
    if fov_crop:
        x0, y0, x1, y1 = bbox if bbox is not None else fov_bbox(img_rgb)
        img_rgb = img_rgb[y0:y1, x0:x1]
    h, w = int(size_hw[0]), int(size_hw[1])
    return cv2.resize(img_rgb, (w, h), interpolation=interpolation)


def cache_path(cache_root: str | Path, size_hw, image_id: str, fov_crop: bool = True) -> Path:
    """data/cache/<H>x<W>/ (FOV-cropped) or data/cache/<H>x<W>_nofov/ (no crop)."""
    sub = f"{int(size_hw[0])}x{int(size_hw[1])}" + ("" if fov_crop else "_nofov")
    return Path(cache_root) / sub / f"{image_id}.png"
