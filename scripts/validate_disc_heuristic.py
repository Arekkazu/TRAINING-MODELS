#!/usr/bin/env python
"""Validate the optic-disc-side heuristic against the manual annotation.

    python scripts/validate_disc_heuristic.py [--annotations data/disc_side_annotations.csv]
                                              [--out results/disc_validation]

Reports, on the images whose disc is visible (annotation left/right):
  * POPULATION accuracy of the heuristic for each manifest (--manifests; default
    data/manifest.csv and data/manifest_fused.csv): the sample over-represents rare
    confidence bins, so the per-stratum accuracies are re-weighted by the stratum
    sizes of the manifest (post-stratification), with a stratified-bootstrap CI.
    This is the number to report;
  * the raw (unweighted) sample accuracy with a Wilson 95 % CI (describes the
    sample only), and the 2x2 confusion matrix (plus "not_visible" counts);
  * accuracy per confidence bin (Wilson CI);
  * accuracy of the file-name laterality (EyePACS eye: right eye -> disc right),
    overall and per bin;
  * recommended low-confidence rule: for each threshold t on a grid, the
    accuracy of "heuristic if confidence >= t, else laterality" (EyePACS), and
    the threshold maximising it. The fallback mode is "laterality" if laterality
    beats the heuristic below the threshold, else "centered" (no disc).
With --gallery, a PNG per confidence bin shows the images where the heuristic
disagrees with the annotation (to study high-confidence failures, audit N4),
plus confusion_by_bin.csv.
Only annotations with protocol blind_v2 are used unless --allow-unblinded (the v1
session showed the image_id and is not blind to laterality).
Outputs: summary.json, by_bin.csv, thresholds.csv, confusion.csv. These numbers come
from a real manual annotation only; with fake annotations (smoke test) they are
meaningless.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.data.disc_annotation import CONF_LABELS, PROTOCOL, accuracy_with_ci, conf_bin, weighted_accuracy

GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]


def analyse(ann: pd.DataFrame, pools: dict | None = None,
            n_boot: int = 2000) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ann = ann.copy()
    ann["conf_bin"] = conf_bin(ann["disc_confidence"]).values
    vis = ann[ann["annotation"].isin(["left", "right"])].copy()
    vis["heur_ok"] = vis["disc_side_heuristic"] == vis["annotation"]
    has_eye = vis["eye"].isin(["left", "right"])
    vis["lat_ok"] = np.where(has_eye, vis["eye"] == vis["annotation"], np.nan)

    confusion = pd.crosstab(ann["annotation"], ann["disc_side_heuristic"]).rename_axis(
        index="annotation", columns="heuristic")
    summary = {"n_annotated": int(len(ann)), "n_not_visible": int((ann["annotation"] == "not_visible").sum()),
               "heuristic_unweighted_sample": accuracy_with_ci(vis["heur_ok"]),
               "laterality_eyepacs": accuracy_with_ci(vis.loc[has_eye, "lat_ok"].astype(bool)),
               "annotators": sorted(ann.get("annotator", pd.Series(dtype=str)).dropna().astype(str).unique())}
    summary["heuristic_weighted"] = {name: weighted_accuracy(vis, pool, "heur_ok", n_boot)
                                     for name, pool in (pools or {}).items()}
    rows = []
    for b in CONF_LABELS:
        sub = vis[vis["conf_bin"] == b]
        h = accuracy_with_ci(sub["heur_ok"])
        lat = accuracy_with_ci(sub.loc[sub["eye"].isin(["left", "right"]), "lat_ok"].astype(bool))
        rows.append({"conf_bin": b, **{f"heuristic_{k}": v for k, v in h.items()},
                     **{f"laterality_{k}": v for k, v in lat.items()},
                     "not_visible": int(((ann["conf_bin"] == b) & (ann["annotation"] == "not_visible")).sum())})
    by_bin = pd.DataFrame(rows)

    ep = vis[has_eye]
    th = []
    for t in GRID:
        low = ep["disc_confidence"] < t
        ok = np.where(low, ep["lat_ok"].astype(bool), ep["heur_ok"])
        th.append({"threshold": t, "n_below": int(low.sum()), **accuracy_with_ci(ok),
                   "heuristic_acc_below": float(ep.loc[low, "heur_ok"].mean()) if low.any() else float("nan"),
                   "laterality_acc_below": float(ep.loc[low, "lat_ok"].mean()) if low.any() else float("nan")})
    thresholds = pd.DataFrame(th)
    if len(ep):
        best = thresholds.sort_values(["accuracy", "threshold"], ascending=[False, True]).iloc[0]
        below_h, below_l = best["heuristic_acc_below"], best["laterality_acc_below"]
        mode = "none" if best["threshold"] == 0 else (
            "laterality" if (np.isfinite(below_l) and below_l > below_h) else "centered")
        summary["recommendation"] = {"low_confidence": mode, "low_confidence_threshold": float(best["threshold"]),
                                     "hybrid_accuracy_eyepacs": float(best["accuracy"]),
                                     "rule": "maximise accuracy of heuristic>=t / laterality<t on EyePACS"}
    return summary, by_bin, thresholds, confusion


def confusion_by_bin(ann: pd.DataFrame) -> pd.DataFrame:
    a = ann.copy()
    a["conf_bin"] = conf_bin(a["disc_confidence"]).values
    return (a.groupby(["conf_bin", "annotation", "disc_side_heuristic"]).size()
             .rename("n").reset_index())


def error_gallery(ann: pd.DataFrame, pools: dict, data_root: Path, out: Path, per_page: int = 24) -> list[Path]:
    """One PNG per confidence bin with the heuristic errors (annotation shown, blind no longer needed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from src.data.io import crop_and_resize, read_rgb
    paths = pd.concat([p[["image_id", "rel_path"]] for p in pools.values()]).drop_duplicates("image_id")
    a = ann[ann["annotation"].isin(["left", "right"])].copy()
    a["conf_bin"] = conf_bin(a["disc_confidence"]).values
    err = a[a["annotation"] != a["disc_side_heuristic"]].merge(paths, on="image_id", how="left")
    written = []
    for b, g in err.groupby("conf_bin"):
        g = g.head(per_page)
        n = len(g)
        cols = min(6, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.4 * rows), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, r in zip(axes.ravel(), g.itertuples()):
            if isinstance(r.rel_path, str):
                ax.imshow(crop_and_resize(read_rgb(data_root / r.rel_path), (256, 368)))
            ax.set_title(f"{r.image_id}\nannot {r.annotation} / heur {r.disc_side_heuristic} "
                         f"(c={r.disc_confidence:.2f})", fontsize=6)
        fig.suptitle(f"heuristic errors, confidence {b} ({len(err[err.conf_bin == b])} errors)", fontsize=9)
        fig.tight_layout()
        safe = b.replace("[", "").replace(")", "").replace("]", "").replace(",", "-")
        path = out / f"errors_conf_{safe}.png"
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
    ap.add_argument("--gallery", action="store_true", help="PNG gallery of the heuristic errors per bin")
    ap.add_argument("--data-root", default="dataset/fused_dataset")
    a = ap.parse_args()
    root = _bootstrap.ROOT
    ann = pd.read_csv(root / a.annotations, dtype={"image_id": str})
    if not a.allow_unblinded:
        if "protocol" not in ann or (ann["protocol"] != PROTOCOL).any():
            raise SystemExit(f"{a.annotations} contains annotations that are not {PROTOCOL} (unblinded); "
                             f"use the blind tool or --allow-unblinded for exploratory use only")
    pools = {Path(m).stem: pd.read_csv(root / m, dtype={"image_id": str}) for m in a.manifests}
    summary, by_bin, thresholds, confusion = analyse(ann, pools, a.n_boot)
    summary["annotations_file"] = a.annotations
    summary["protocols"] = sorted(ann.get("protocol", pd.Series(["unknown"])).fillna("unknown").unique())
    out = Path(a.out)
    out = out if out.is_absolute() else root / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    by_bin.to_csv(out / "by_bin.csv", index=False, lineterminator="\n")
    thresholds.to_csv(out / "thresholds.csv", index=False, lineterminator="\n")
    confusion.to_csv(out / "confusion.csv", lineterminator="\n")
    confusion_by_bin(ann[ann["annotation"].notna()]).to_csv(out / "confusion_by_bin.csv", index=False,
                                                            lineterminator="\n")
    if a.gallery:
        for pth in error_gallery(ann, pools, root / a.data_root, out):
            print(f"gallery: {pth}")
    print(json.dumps(summary, indent=2, default=float))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
