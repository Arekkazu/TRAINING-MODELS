#!/usr/bin/env python
"""Sensitivity analysis (deviation D4, post hoc): localisation comparisons with seed variance.

The pre-specified analysis (PROTOCOL.md) averages each configuration's per-image score over its seeds and tests
A4 vs comparator with a Wilcoxon signed-rank test over images, so training-seed variability does not enter the
uncertainty. This script repeats the same comparisons with the two-level bootstrap used for classification
(D1): in each replicate the 81 IDRiD images are resampled with replacement (the same draw for both models) and
each configuration's seeds are resampled with replacement; the statistic is the mean over the drawn seeds of the
mean over the drawn images. Two-sided bootstrap p; Holm within the same families as the protocol.

    python scripts/localization_seed_bootstrap.py [--per-image results/localization_idrid/per_image]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from localization_idrid import ABLATION_COMPARATORS, BASELINE_COMPARATORS, SEEDS  # noqa: E402
from src.evaluation.statistical_tests import holm_adjust  # noqa: E402

ENDPOINTS_PRIMARY = ["auroc_lesions"]
ENDPOINTS_SECONDARY = ["energy_lesions", "pointing_lesions", "iou10_lesions", "energy_OD"]


def load(per_image: Path, config: str) -> np.ndarray:
    """[n_seeds, n_images, n_endpoints] for the DR Grad-CAM, images sorted by id."""
    out = []
    for s in SEEDS:
        d = pd.read_csv(per_image / f"{config}_s{s}.csv")
        d = d[d["map"] == "gradcam_dr"].sort_values("image_id")
        out.append(d[ENDPOINTS_PRIMARY + ENDPOINTS_SECONDARY].to_numpy(float))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-image", default=str(ROOT / "results/localization_idrid/per_image"))
    ap.add_argument("--out", default=str(ROOT / "results/localization_idrid/tables/localization_seed_bootstrap.csv"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    per_image = Path(a.per_image)
    configs = ["A4", *ABLATION_COMPARATORS, *BASELINE_COMPARATORS]
    data = {c: load(per_image, c) for c in configs}
    n_img = data["A4"].shape[1]
    rng = np.random.default_rng(a.seed)
    img_draws = rng.integers(n_img, size=(a.n_boot, n_img))
    seed_draws = {c: rng.integers(len(SEEDS), size=(a.n_boot, len(SEEDS))) for c in configs}

    def reps(c):  # [B, n_endpoints]
        x = data[c]                                   # [S, N, E]
        per_seed = np.nanmean(x[:, img_draws, :], axis=2)  # [S, B, E]: mean over drawn images, per seed
        sd = seed_draws[c]                            # [B, S]
        return np.nanmean(per_seed[sd, np.arange(a.n_boot)[:, None], :], axis=1)

    R = {c: reps(c) for c in configs}
    point = {c: np.nanmean(np.nanmean(data[c], axis=1), axis=0) for c in configs}
    eps = ENDPOINTS_PRIMARY + ENDPOINTS_SECONDARY
    rows = []
    families = [("loc-ablation-primary", ABLATION_COMPARATORS, ENDPOINTS_PRIMARY),
                ("loc-baselines-primary", BASELINE_COMPARATORS, ENDPOINTS_PRIMARY),
                ("loc-secondary", [*ABLATION_COMPARATORS, *BASELINE_COMPARATORS], ENDPOINTS_SECONDARY)]
    for fam, comps, endpoints in families:
        for c in comps:
            for e in endpoints:
                j = eps.index(e)
                d = R["A4"][:, j] - R[c][:, j]
                d = d[~np.isnan(d)]
                B = len(d)
                p = min(1.0, 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1)))
                rows.append({"family": fam, "endpoint": e, "group_a": "A4", "group_b": c,
                             "estimate_a": point["A4"][j], "estimate_b": point[c][j],
                             "mean_diff": point["A4"][j] - point[c][j],
                             "ci_low": np.quantile(d, 0.025), "ci_high": np.quantile(d, 0.975), "p_value": p,
                             "test": "two-level bootstrap (images x seeds), post hoc (D4)", "n_boot": B})
    df = pd.DataFrame(rows)
    df["p_adjusted"] = np.nan
    for fam, g in df.groupby("family"):
        df.loc[g.index, "p_adjusted"] = holm_adjust(g["p_value"].to_numpy())
        df.loc[g.index, "family_size"] = len(g)
    df["significant_holm"] = df["p_adjusted"] < 0.05
    df.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(df[["family", "endpoint", "group_b", "mean_diff", "ci_low", "ci_high", "p_adjusted",
              "significant_holm"]].round(4).to_string())
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
