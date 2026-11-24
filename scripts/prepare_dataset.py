#!/usr/bin/env python
"""Optional: cache FOV-cropped, resized images in data/cache/<H>x<W>/ (PNG, lossless).

    python scripts/prepare_dataset.py [--workers 8] [hydra overrides]

The dataset reads the cache when data.use_cache=true and the file exists,
otherwise it crops/resizes on the fly (identical result).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import _bootstrap  # noqa: F401

from src.data.dataset import load_manifest
from src.data.io import cache_path, crop_and_resize, read_rgb, write_png


def _one(args):
    src, dst, size, fov = args
    if not dst.exists():
        write_png(dst, crop_and_resize(read_rgb(src), size, fov_crop=fov))
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args, overrides = ap.parse_known_args()
    cfg = _bootstrap.compose(overrides)
    root = _bootstrap.ROOT
    df = load_manifest(root / cfg.paths.manifest, None, cfg.data.get("max_per_class"), cfg.seed)
    size = tuple(cfg.data.image_size)
    jobs = [(root / cfg.paths.data_root / r.rel_path, cache_path(root / cfg.paths.cache_dir, size, r.image_id, bool(cfg.data.fov_crop)),
             size, bool(cfg.data.fov_crop)) for r in df.itertuples()]
    done = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for done_i in ex.map(_one, jobs, chunksize=16):
            done += done_i
            if done % 500 == 0:
                print(f"  {done}/{len(jobs)}")
    print(f"cached {done} images in {cache_path(root / cfg.paths.cache_dir, size, 'x', bool(cfg.data.fov_crop)).parent}")


if __name__ == "__main__":
    main()
