#!/usr/bin/env python
"""Localisation comparisons with seed variance: two-level bootstrap (D4), few-seed t-test (D6), equivalence (D7).

The pre-specified IDRiD analysis (results/localization_idrid/PROTOCOL.md) averages each configuration's per-image
score over its seeds and tests A4 vs comparator with a Wilcoxon signed-rank test over images, so training-seed
variability does not enter the uncertainty. Here, in each replicate the images are resampled with replacement (the
same draw for both models) and each configuration's seeds are resampled with replacement; the statistic is the mean
over the drawn seeds of the mean over the drawn images. Two-sided bootstrap p; Holm within the protocol's families.
Primary contrasts also get the t-test and, for A0-A6, the equivalence test of results/localization_ddr/PROTOCOL.md.

    # published D4 table (3 seeds, B = 2000)
    python scripts/localization_seed_bootstrap.py --seeds 42 43 44 --n-boot 2000
    # five seeds
    python scripts/localization_seed_bootstrap.py --seeds 42 43 44 45 46 --n-boot 20000 --out <new file>
    python scripts/localization_seed_bootstrap.py --dataset ddr --seeds 42 43 44 45 46 --n-boot 20000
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
from src.evaluation.small_sample import annotate_family, bootstrap_p, equivalence, image_t  # noqa: E402

PRIMARY = "auroc_lesions"
SECONDARY = {"idrid": ["energy_lesions", "pointing_lesions", "iou10_lesions", "energy_OD"],
             "ddr": ["energy_lesions", "pointing_lesions", "iou10_lesions"]}
PREFIX = {"idrid": "loc", "ddr": "ddr"}
AUROC_MARGIN = 0.02
TEST = {"idrid": "two-level bootstrap (images x seeds), post hoc (D4)",
        "ddr": "two-level bootstrap (images x seeds), specified before the evaluation"}


def load(per_image: Path, config: str, seeds, endpoints, keep=None):
    """[n_seeds, n_images, n_endpoints] for the DR Grad-CAM, images sorted by id."""
    out, ids = [], None
    for s in seeds:
        d = pd.read_csv(per_image / f"{config}_s{s}.csv", dtype={"image_id": str})
        d = d[d["map"] == "gradcam_dr"].sort_values("image_id")
        if keep is not None:
            d = d[d["image_id"].isin(keep)]
        if ids is None:
            ids = list(d["image_id"])
        elif list(d["image_id"]) != ids:
            raise SystemExit(f"{config}_s{s}: different image set")
        out.append(d[endpoints].to_numpy(float))
    return np.stack(out), ids


def replicates(x: np.ndarray, img_draws: np.ndarray, seed_draws: np.ndarray, chunk: int = 500) -> np.ndarray:
    """[B, n_endpoints]; computed in blocks so that B = 20,000 fits in memory."""
    B = len(img_draws)
    out = np.empty((B, x.shape[2]))
    for a in range(0, B, chunk):
        b = min(a + chunk, B)
        per_seed = np.nanmean(x[:, img_draws[a:b], :], axis=2)          # [S, b-a, E]
        out[a:b] = np.nanmean(per_seed[seed_draws[a:b], np.arange(b - a)[:, None], :], axis=1)
    return out


def analyse(per_image: Path, dataset: str, seeds, n_boot: int, seed: int, keep=None) -> pd.DataFrame:
    secondary, pre = SECONDARY[dataset], PREFIX[dataset]
    eps = [PRIMARY, *secondary]
    configs = ["A4", *ABLATION_COMPARATORS, *BASELINE_COMPARATORS]
    data, ids = {}, None
    for c in configs:
        data[c], i = load(per_image, c, seeds, eps, keep)
        if ids is not None and i != ids:
            raise SystemExit(f"{c}: different image set")
        ids = i
    n_img = len(ids)
    rng = np.random.default_rng(seed)
    img_draws = rng.integers(n_img, size=(n_boot, n_img))
    seed_draws = {c: rng.integers(len(seeds), size=(n_boot, len(seeds))) for c in configs}
    R = {c: replicates(data[c], img_draws, seed_draws[c]) for c in configs}
    point = {c: np.nanmean(np.nanmean(data[c], axis=1), axis=0) for c in configs}
    rows = []
    families = [(f"{pre}-ablation-primary", ABLATION_COMPARATORS, [PRIMARY]),
                (f"{pre}-baselines-primary", BASELINE_COMPARATORS, [PRIMARY]),
                (f"{pre}-secondary", [*ABLATION_COMPARATORS, *BASELINE_COMPARATORS], secondary)]
    for fam, comps, endpoints in families:
        for c in comps:
            for e in endpoints:
                j = eps.index(e)
                d = R["A4"][:, j] - R[c][:, j]
                d = d[~np.isnan(d)]
                rec = {"family": fam, "endpoint": e, "group_a": "A4", "group_b": c,
                       "estimate_a": point["A4"][j], "estimate_b": point[c][j],
                       "mean_diff": point["A4"][j] - point[c][j],
                       "ci_low": np.quantile(d, 0.025), "ci_high": np.quantile(d, 0.975),
                       "p_value": bootstrap_p(d), "test": TEST[dataset], "n_boot": len(d),
                       "n_images": n_img, "seeds": " ".join(map(str, seeds))}
                if e == PRIMARY:
                    t = image_t(data["A4"][:, :, j], data[c][:, :, j])
                    rec.update(t)
                    if c in ABLATION_COMPARATORS:
                        rec.update(equivalence(d, t["t_ci90_low"], t["t_ci90_high"], AUROC_MARGIN))
                rows.append(rec)
    df = annotate_family(pd.DataFrame(rows))
    df["significant_holm"] = df["p_adjusted"] < 0.05
    from src.evaluation.statistical_tests import holm_adjust
    df["t_p_adjusted"] = np.nan
    for _, g in df[df["endpoint"] == PRIMARY].groupby("family"):
        df.loc[g.index, "t_p_adjusted"] = holm_adjust(g["t_p"].to_numpy())
    prim = df["endpoint"] == PRIMARY
    df["seed_robust"] = pd.Series(pd.NA, index=df.index, dtype="object")
    df.loc[prim, "seed_robust"] = (df.loc[prim, "decision"] == "significant") & (df.loc[prim, "t_p_adjusted"] < 0.05)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="idrid", choices=list(PREFIX))
    ap.add_argument("--per-image", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--uncorrected-only", action="store_true",
                    help="DDR sensitivity analysis (D8): only images whose crop needed no correction")
    ap.add_argument("--images", default=str(ROOT / "results/localization_ddr/images.csv"))
    a = ap.parse_args()
    base = ROOT / f"results/localization_{a.dataset}"
    per_image = Path(a.per_image) if a.per_image else base / "per_image"
    out = Path(a.out) if a.out else base / "tables/localization_seed_bootstrap.csv"
    if a.out is None and a.dataset == "idrid" and (tuple(a.seeds) != SEEDS or a.n_boot != 2000):
        raise SystemExit("the default file is the published D4 table (3 seeds, B = 2000); pass --out")
    keep = None
    if a.uncorrected_only:
        if a.dataset != "ddr" or a.out is None:
            raise SystemExit("--uncorrected-only needs --dataset ddr and an explicit --out")
        im = pd.read_csv(a.images, dtype={"image_id": str})
        keep = set(im.loc[~im["crop_corrected"].astype(bool), "image_id"])
    df = analyse(per_image, a.dataset, a.seeds, a.n_boot, a.seed, keep)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(df[["family", "endpoint", "group_b", "mean_diff", "ci_low", "ci_high", "p_adjusted", "decision",
              "t_p_adjusted", "seed_robust"]].round(4).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
