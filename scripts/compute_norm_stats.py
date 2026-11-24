#!/usr/bin/env python
"""Per-channel mean/std of the TRAIN split only -> data/norm_stats.json.

Images are FOV-cropped and resized to data.image_size exactly as in training
(no augmentation); statistics are in [0, 1] intensity units over all pixels.

    python scripts/compute_norm_stats.py [hydra overrides, e.g. data.image_size=[512,736]]
    python scripts/compute_norm_stats.py --out results/smoke/norm_stats.json data.max_per_class=10
    python scripts/compute_norm_stats.py --out results/norm_stats_check.json --compare data/norm_stats.json

An existing output file is never overwritten without --force (the default
output data/norm_stats.json is versioned).
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np

from src.data.dataset import RetinaDataset, load_manifest


def compute(cfg, out_path: Path) -> dict:
    root = _bootstrap.ROOT
    df = load_manifest(root / cfg.paths.manifest, "train", cfg.data.get("max_per_class"), cfg.seed)
    assert set(df["split"]) == {"train"}
    ds = RetinaDataset(df, root / cfg.paths.data_root, cfg.data.image_size, train=False,
                       cache_root=(root / cfg.paths.cache_dir) if cfg.data.use_cache else None,
                       fov_crop=cfg.data.fov_crop)
    s = np.zeros(3, np.float64)
    ss = np.zeros(3, np.float64)
    n = 0
    for i in range(len(ds)):
        img = ds.load_image(i).astype(np.float64) / 255.0
        s += img.sum(axis=(0, 1))
        ss += (img ** 2).sum(axis=(0, 1))
        n += img.shape[0] * img.shape[1]
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(ds)}")
    mean = s / n
    std = np.sqrt(ss / n - mean ** 2)
    res = {"mean": [round(float(v), 6) for v in mean], "std": [round(float(v), 6) for v in std],
           "split": "train", "n_images": len(ds), "image_size": list(cfg.data.image_size),
           "fov_crop": bool(cfg.data.fov_crop), "manifest": str(cfg.paths.manifest)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="default: paths.norm_stats")
    ap.add_argument("--force", action="store_true", help="overwrite an existing output file")
    ap.add_argument("--compare", default=None,
                    help="after computing, compare with this JSON (e.g. the versioned data/norm_stats.json)")
    args, overrides = ap.parse_known_args()
    cfg = _bootstrap.compose(overrides)
    out = Path(args.out) if args.out else _bootstrap.ROOT / cfg.paths.norm_stats
    out = out if out.is_absolute() else _bootstrap.ROOT / out
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists (it is versioned for data/norm_stats.json). Use --out <other file> "
                         f"to recompute and --compare to check it, or --force to overwrite.")
    res = compute(cfg, out)
    if args.compare:
        ref = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        diff = max(abs(a - b) for k in ("mean", "std") for a, b in zip(res[k], ref[k]))
        print(f"max |difference| vs {args.compare}: {diff:.2e}")
        if diff > 1e-4:
            raise SystemExit("normalisation statistics differ from the reference by more than 1e-4")


if __name__ == "__main__":
    main()
