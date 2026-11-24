#!/usr/bin/env python
"""Parameter grid of the disc-side heuristic v2 on the DEVELOPMENT set only.

    python scripts/dev_disc_grid.py [--out results/disc_validation/dev_v1/grid.csv]

Reproduces the selection in results/disc_validation/PROTOCOL.md. This is the
development harness used on 2026-11-24, moved into the repository after the fact
(final audit): same data, grid and criterion. It reads ONLY
data/disc_side_annotations_unblinded_v1.csv (+ its sample file for the paths);
the blind test annotations are never touched.

* images: the 221 dev images with a visible disc, downscaled to 512 px width
  (INTER_AREA) before the heuristic, exactly as in the original run (the
  heuristic then works at 256 px; validate_disc_heuristic.py on full-resolution
  images gives the same dev accuracy, 209/221);
* grid (72): rim_frac {0.05, 0.12, 0.20} x background_sigma {0.08, 0.15} x
  sigma_small {0.02, 0.03, 0.045} x sigma_large {0.08, 0.15} x channel
  {green, red_green};
* criterion: raw accuracy against the annotation; expected maximum 0.9457
  (rim 0.12, background 0.15, sigma 0.03/0.08, red_green), the DiscParams defaults.
"""
import argparse
import itertools
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from src.data.disc_side import DiscParams, estimate_disc_side_v2
from src.data.io import read_rgb

GRID = {"rim_frac": [0.05, 0.12, 0.20], "background_sigma": [0.08, 0.15],
        "sigma_small": [0.02, 0.03, 0.045], "sigma_large": [0.08, 0.15], "channel": ["green", "red_green"]}


def load_dev(root: Path, prescale: int = 512):
    ann = pd.read_csv(root / "data/disc_side_annotations_unblinded_v1.csv", dtype={"image_id": str})
    samp = pd.read_csv(root / "data/disc_side_annotation_sample_unblinded_v1.csv", dtype={"image_id": str})
    ann = ann.merge(samp[["image_id", "rel_path"]], on="image_id")
    ann = ann[ann["annotation"].isin(["left", "right"])].reset_index(drop=True)
    imgs = {}
    for r in ann.itertuples():
        im = read_rgb(root / "dataset/fused_dataset" / r.rel_path)
        if prescale:
            s = prescale / im.shape[1]
            im = cv2.resize(im, (prescale, int(round(im.shape[0] * s))), interpolation=cv2.INTER_AREA)
        imgs[r.image_id] = im
    return ann, imgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/disc_validation/dev_v1/grid.csv")
    ap.add_argument("--prescale", type=int, default=512)
    a = ap.parse_args()
    root = _bootstrap.ROOT
    ann, imgs = load_dev(root, a.prescale)
    truth = ann["annotation"].to_numpy()
    print(f"dev images with a visible disc: {len(ann)}; v1 heuristic accuracy "
          f"{(ann['disc_side_heuristic'] == ann['annotation']).mean():.4f}")
    rows = []
    keys = list(GRID)
    for values in itertools.product(*GRID.values()):
        p = DiscParams(**dict(zip(keys, values)))
        pred = np.array([estimate_disc_side_v2(imgs[i], p)[0] for i in ann["image_id"]])
        rows.append({**dict(zip(keys, values)), "dev_correct": int((pred == truth).sum()),
                     "dev_n": len(truth), "dev_accuracy": float((pred == truth).mean())})
    df = pd.DataFrame(rows).sort_values("dev_accuracy", ascending=False, kind="stable").reset_index(drop=True)
    df.insert(0, "dev_rank", df["dev_accuracy"].rank(ascending=False, method="min").astype(int))
    out = root / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    print(df.head(8).to_string(index=False))
    best = df.iloc[0]
    d = DiscParams()
    chosen = all(best[k] == getattr(d, k) for k in keys)
    print(f"maximum {best['dev_accuracy']:.4f}; equals the DiscParams defaults: {chosen} -> {out}")


if __name__ == "__main__":
    main()
