"""Manifest-driven retinal dataset.

Each item: ``{"image": [3,H,W] float, "prior": [1,H,W] float in [0,1],
"label": int, "index": int}``; ``index`` points to the row of
``dataset.df`` that holds the metadata (image_id, patient_id, eye, source...).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..anatomical_maps import PriorBank, PriorParams, resolve_prior_key
from .io import cache_path, crop_and_resize, read_rgb
from .transforms import AugParams, TrainAugment, normalize

SPLITS = ("train", "val", "test")


def load_manifest(path: str | Path, split: str | None = None,
                  max_per_class: int | None = None, seed: int = 42) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"image_id": str, "patient_id": str})
    if split is not None:
        if split not in SPLITS:
            raise ValueError(split)
        df = df[df["split"] == split]
    if max_per_class:
        parts = [g.sample(n=min(len(g), int(max_per_class)), random_state=seed)
                 for _, g in df.groupby(["split", "grade"], sort=True)]
        df = pd.concat(parts)
    return df.sort_values(["grade", "image_id"]).reset_index(drop=True)


def load_norm_stats(path: str | Path) -> tuple[list[float], list[float]]:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return d["mean"], d["std"]


class RetinaDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_root: str | Path, image_size,
                 prior_type: str = "anatomical", prior_params: PriorParams = PriorParams(),
                 mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25), train: bool = False,
                 aug: AugParams | None = None, cache_root: str | Path | None = None,
                 fov_crop: bool = True, low_confidence: str = "none",
                 low_confidence_threshold: float = 0.1, high_confidence_threshold: float | None = None):
        self.df = df.reset_index(drop=True)
        self.data_root = Path(data_root)
        self.size = (int(image_size[0]), int(image_size[1]))
        self.priors = PriorBank(prior_type, *self.size, params=prior_params)
        self.mean, self.std = list(mean), list(std)
        self.train = bool(train)
        self.augment = TrainAugment(aug or AugParams()) if self.train else None
        self.cache_root = Path(cache_root) if cache_root else None
        self.fov_crop = fov_crop
        conf = self.df["disc_confidence"] if "disc_confidence" in self.df else pd.Series([None] * len(self.df))
        eye = self.df["eye"] if "eye" in self.df else pd.Series(["unknown"] * len(self.df))
        self.prior_keys = [resolve_prior_key(s, None if c is None else float(c), e, low_confidence,
                                             float(low_confidence_threshold),
                                             None if high_confidence_threshold is None
                                             else float(high_confidence_threshold))
                           for s, c, e in zip(self.df["disc_side"], conf, eye)]

    def __len__(self) -> int:
        return len(self.df)

    def load_image(self, i: int) -> np.ndarray:
        """uint8 RGB [H,W,3], FOV-cropped and resized to image_size (cache if present)."""
        row = self.df.iloc[i]
        if self.cache_root is not None:
            cp = cache_path(self.cache_root, self.size, row["image_id"], self.fov_crop)
            if cp.exists():
                return read_rgb(cp)
        img = read_rgb(self.data_root / row["rel_path"])
        return crop_and_resize(img, self.size, fov_crop=self.fov_crop)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        img = self.load_image(i).astype(np.float32) / 255.0
        prior = self.priors(self.prior_keys[i]).copy()
        if self.train:
            rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
            img, prior = self.augment(img, prior, rng)
        img = normalize(img, self.mean, self.std)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
            "prior": torch.from_numpy(np.ascontiguousarray(prior))[None],
            "label": int(row["grade"]),
            "index": i,
        }


def _check_norm_stats_size(path, image_size) -> None:
    """Warn when the normalisation statistics were computed at another resolution."""
    import warnings
    try:
        with open(path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return
    if "image_size" in meta and list(meta["image_size"]) != [int(v) for v in image_size]:
        warnings.warn(f"{path} was computed at {meta['image_size']} but data.image_size={list(image_size)}")


def build_dataset(cfg: Mapping, split: str, root: Path, train: bool | None = None,
                  df: pd.DataFrame | None = None, data_root: Path | None = None) -> RetinaDataset:
    """Build the dataset of one split from the resolved config.

    ``df`` + ``data_root`` build an external set (e.g. APTOS 2019) with exactly the
    same preprocessing, prior and train-split normalisation; no image cache."""
    paths, data = cfg["paths"], cfg["data"]
    if df is None:
        df = load_manifest(root / paths["manifest"], split, data.get("max_per_class"), cfg["seed"])
    mean, std = load_norm_stats(root / paths["norm_stats"])
    _check_norm_stats_size(root / paths["norm_stats"], data["image_size"])
    is_train = (split == "train") if train is None else train
    return RetinaDataset(
        df, Path(data_root) if data_root is not None else root / paths["data_root"], data["image_size"],
        prior_type=cfg["model"]["prior_type"],
        prior_params=PriorParams.from_cfg(cfg.get("prior")),
        mean=mean, std=std, train=is_train,
        aug=AugParams.from_cfg(cfg.get("augmentation")),
        cache_root=(root / paths["cache_dir"]) if (data.get("use_cache", True) and data_root is None) else None,
        fov_crop=data.get("fov_crop", True),
        low_confidence=(cfg.get("prior") or {}).get("low_confidence", "none"),
        low_confidence_threshold=(cfg.get("prior") or {}).get("low_confidence_threshold", 0.1),
        high_confidence_threshold=(cfg.get("prior") or {}).get("high_confidence_threshold", None),
    )
