#!/usr/bin/env python
"""Evaluate the optic-disc-side heuristic against a manual annotation.

    # TEST (once): the blind annotation -> results/disc_validation/ (used by preflight)
    python scripts/validate_disc_heuristic.py --gallery
    # DEVELOPMENT: the unblinded v1 set
    python scripts/validate_disc_heuristic.py --annotations data/disc_side_annotations_unblinded_v1.csv \
        --allow-unblinded --out results/disc_validation/dev_v1 --gallery

Protocol (results/disc_validation/PROTOCOL.md): heuristic v2 and the disc rule
were developed on the v1 set only; the blind set (blind_v2) is evaluated once.

The heuristic predictions come from the CURRENT manifests (columns
disc_side_heuristic / disc_confidence = v2, *_v1 = previous heuristic), joined by
image_id. Reported, on the images whose disc is visible:
  * accuracy of v2 and of v1: raw sample (Wilson CI) and POPULATION accuracy for
    each manifest, post-stratified by source x grade x v1-confidence bin (the
    sampling design) with a stratified-bootstrap CI;
  * accuracy of the disc rule in config/config.yaml (prior.low_confidence,
    low/high thresholds) as used by the training data loader: a centred
    (disc-free) prior scores 0.5;
  * file-name laterality accuracy (EyePACS);
  * per-bin tables (v1 bins of the design and v2 confidence bins), confusion
    matrices, and with --gallery one PNG of the remaining v2 errors per v2 bin.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.anatomical_maps import resolve_prior_key
from src.data.disc_annotation import CONF_LABELS, PROTOCOL, accuracy_with_ci, conf_bin, weighted_accuracy
from src.data.disc_side import HEURISTIC_VERSION, DiscParams

V2_BINS = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0000001]
V2_LABELS = ["[0,0.05)", "[0.05,0.1)", "[0.1,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,1]"]


def v2_bin(conf) -> pd.Series:
    return pd.cut(pd.Series(conf, dtype=float), V2_BINS, labels=V2_LABELS, right=False).astype(str)


def join_heuristics(ann: pd.DataFrame, pools: dict) -> pd.DataFrame:
    cols = ["image_id", "rel_path", "disc_side_heuristic", "disc_confidence", "disc_side_heuristic_v1",
            "disc_confidence_v1"]
    pool = pd.concat([p[[c for c in cols if c in p]] for p in pools.values()]).drop_duplicates("image_id")
    a = ann.rename(columns={"disc_side_heuristic": "heur_at_annotation",
                            "disc_confidence": "conf_at_annotation"})
    a = a.merge(pool, on="image_id", how="left", validate="one_to_one")
    missing = a["disc_side_heuristic"].isna().sum()
    if missing:
        raise SystemExit(f"{missing} annotated images are not in the manifests")
    # the design strata = v1 confidence recorded at annotation time
    a["conf_bin"] = conf_bin(a["conf_at_annotation"]).values
    a["disc_confidence"] = a["disc_confidence"].astype(float)
    return a


def analyse(ann: pd.DataFrame, pools: dict, rule: dict, n_boot: int = 2000):
    a = join_heuristics(ann, pools)
    vis = a[a["annotation"].isin(["left", "right"])].copy()
    vis["ok_v2"] = vis["disc_side_heuristic"] == vis["annotation"]
    vis["ok_v1"] = vis["disc_side_heuristic_v1"] == vis["annotation"]
    has_eye = vis["eye"].isin(["left", "right"])
    vis["lat_ok"] = np.where(has_eye, vis["eye"] == vis["annotation"], np.nan)
    keys = [resolve_prior_key(s, float(c), e, rule["mode"], float(rule["t_low"]), rule["t_high"])
            for s, c, e in zip(vis["disc_side_heuristic"], vis["disc_confidence"], vis["eye"])]
    vis["rule_key"] = keys
    vis["rule_score"] = np.where(vis["rule_key"] == "center", 0.5,
                                 (vis["rule_key"] == vis["annotation"]).astype(float))
    vis["v2_bin"] = v2_bin(vis["disc_confidence"]).values

    summary = {
        "n_annotated": int(len(a)), "n_not_visible": int((a["annotation"] == "not_visible").sum()),
        "n_visible": int(len(vis)), "heuristic_version": HEURISTIC_VERSION,
        "heuristic_params": DiscParams().__dict__, "rule": rule,
        "v2_unweighted_sample": accuracy_with_ci(vis["ok_v2"]),
        "v1_unweighted_sample": accuracy_with_ci(vis["ok_v1"]),
        "laterality_eyepacs": accuracy_with_ci(vis.loc[has_eye, "lat_ok"].astype(bool)),
        "rule_score_unweighted": float(vis["rule_score"].mean()),
        "rule_n_fallback": int((vis["rule_key"] != vis["disc_side_heuristic"]).sum()),
        "v2_weighted": {n: weighted_accuracy(vis, p, "ok_v2", n_boot) for n, p in pools.items()},
        "v1_weighted": {n: weighted_accuracy(vis, p, "ok_v1", n_boot) for n, p in pools.items()},
        "rule_weighted": {n: weighted_accuracy(vis, p, "rule_score", n_boot) for n, p in pools.items()},
        "annotators": sorted(a.get("annotator", pd.Series(dtype=str)).dropna().astype(str).unique()),
    }

    def table(col, labels):
        rows = []
        for b in labels:
            sub = vis[vis[col] == b]
            rows.append({"bin_type": col, "bin": b, **{f"v2_{k}": v for k, v in accuracy_with_ci(sub["ok_v2"]).items()},
                         **{f"v1_{k}": v for k, v in accuracy_with_ci(sub["ok_v1"]).items()},
                         **{f"laterality_{k}": v for k, v in
                            accuracy_with_ci(sub.loc[sub["eye"].isin(["left", "right"]), "lat_ok"].astype(bool)).items()}})
        return pd.DataFrame(rows)
    by_bin = pd.concat([table("conf_bin", CONF_LABELS), table("v2_bin", V2_LABELS)], ignore_index=True)
    confusion = pd.crosstab([a["annotation"]], [a["disc_side_heuristic"]]).rename_axis(
        index="annotation", columns="heuristic_v2")
    return summary, by_bin, confusion, vis


def error_gallery(vis: pd.DataFrame, data_root: Path, out: Path, per_page: int = 24):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data.io import crop_and_resize, read_rgb
    err = vis[~vis["ok_v2"]]
    written = []
    for b, g in err.groupby("v2_bin"):
        g = g.head(per_page)
        cols = min(6, len(g))
        rows = (len(g) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.4 * rows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, r in zip(axes.ravel(), g.itertuples()):
            ax.imshow(crop_and_resize(read_rgb(data_root / r.rel_path), (256, 368)))
            ax.set_title(f"{r.image_id}\nannot {r.annotation} / v2 {r.disc_side_heuristic} "
                         f"(c={r.disc_confidence:.2f})", fontsize=6)
        fig.suptitle(f"heuristic v2 errors, v2 confidence {b} ({len(err[err.v2_bin == b])} errors)", fontsize=9)
        fig.tight_layout()
        safe = b.replace("[", "").replace(")", "").replace("]", "").replace(",", "-")
        path = out / f"errors_v2_conf_{safe}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        written.append(path)
    return written


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default="data/disc_side_annotations.csv")
    ap.add_argument("--manifests", nargs="*", default=["data/manifest.csv", "data/manifest_fused.csv"])
    ap.add_argument("--out", default="results/disc_validation")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--allow-unblinded", action="store_true")
    ap.add_argument("--gallery", action="store_true")
    ap.add_argument("--data-root", default="dataset/fused_dataset")
    a = ap.parse_args()
    root = _bootstrap.ROOT
    ann = pd.read_csv(root / a.annotations, dtype={"image_id": str})
    protocols = sorted(ann.get("protocol", pd.Series(["unknown"] * len(ann))).fillna("unknown").unique())
    if not a.allow_unblinded and protocols != [PROTOCOL]:
        raise SystemExit(f"{a.annotations} contains annotations that are not {PROTOCOL}; use --allow-unblinded "
                         f"for the development set only")
    cfg = _bootstrap.compose([])
    rule = {"mode": str(cfg.prior.low_confidence), "t_low": float(cfg.prior.low_confidence_threshold),
            "t_high": None if cfg.prior.get("high_confidence_threshold") is None
            else float(cfg.prior.high_confidence_threshold),
            "disc_heuristic": str(cfg.prior.get("disc_heuristic", "v1"))}
    pools = {Path(m).stem: pd.read_csv(root / m, dtype={"image_id": str}) for m in a.manifests}
    for name, p in pools.items():
        if "disc_side_heuristic_v1" not in p:
            raise SystemExit(f"{name} has no v2 heuristic columns: run scripts/update_disc_side.py first")
    summary, by_bin, confusion, vis = analyse(ann, pools, rule, a.n_boot)
    summary["annotations_file"] = a.annotations
    summary["protocols"] = protocols
    out = Path(a.out)
    out = out if out.is_absolute() else root / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    by_bin.to_csv(out / "by_bin.csv", index=False, lineterminator="\n")
    confusion.to_csv(out / "confusion.csv", lineterminator="\n")
    vis.drop(columns=["rel_path"]).to_csv(out / "per_image.csv", index=False, lineterminator="\n")
    if a.gallery:
        for pth in error_gallery(vis, root / a.data_root, out):
            print(f"gallery: {pth}")
    print(json.dumps({k: summary[k] for k in ("n_visible", "v2_unweighted_sample", "v1_unweighted_sample",
                                              "rule_score_unweighted", "v2_weighted", "rule")},
                     indent=2, default=float))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
