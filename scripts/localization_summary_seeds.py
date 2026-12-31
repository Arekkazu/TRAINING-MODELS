#!/usr/bin/env python
"""Descriptive localisation summary over all seeds (no tests): mean over images per seed, then mean and SD over seeds.

    python scripts/localization_summary_seeds.py --dataset ddr --out results/localization_ddr/tables/localization_summary.csv

Reference maps (anatomical prior, centred Gaussian, uniform) have a single value. Columns *_MA/HE/EX/SE: lesion types.
"""
import argparse

import _bootstrap
import pandas as pd

ENDPOINTS = ["auroc_lesions", "energy_lesions", "pointing_lesions", "iou10_lesions",
             "auroc_MA", "auroc_HE", "auroc_EX", "auroc_SE"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["idrid", "ddr"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    files = sorted((_bootstrap.ROOT / f"results/localization_{a.dataset}/per_image").glob("*.csv"))
    d = pd.concat([pd.read_csv(f, dtype={"image_id": str}) for f in files])
    d = d[d["map"].isin(["gradcam_dr", "reference"]) & ~d["config"].astype(str).str.contains("_lam")]
    eps = [e for e in ENDPOINTS if e in d]
    by = d.groupby(["map", "config", "seed"])[eps].mean()
    g = by.groupby(["map", "config"])
    out = pd.concat([g.mean().add_suffix("_mean"), g.std(ddof=1).add_suffix("_sd"), g.size().rename("n_seeds"),
                     d.groupby(["map", "config"])["image_id"].nunique().rename("n_images")], axis=1)
    p = _bootstrap.ROOT / a.out
    p.parent.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_csv(p, index=False)


if __name__ == "__main__":
    main()
