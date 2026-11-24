#!/usr/bin/env python
"""Validate the optic-disc-side heuristic against the manual annotation.

    python scripts/validate_disc_heuristic.py [--annotations data/disc_side_annotations.csv]
                                              [--out results/disc_validation]

Reports, on the images whose disc is visible (annotation left/right):
  * accuracy of the heuristic with a Wilson 95 % CI, and the 2x2 confusion
    matrix (plus how many images were "not_visible");
  * accuracy per confidence bin (Wilson CI);
  * accuracy of the file-name laterality (EyePACS eye: right eye -> disc right),
    overall and per bin;
  * recommended low-confidence rule: for each threshold t on a grid, the
    accuracy of "heuristic if confidence >= t, else laterality" (EyePACS), and
    the threshold maximising it. The fallback mode is "laterality" if laterality
    beats the heuristic below the threshold, else "centered" (no disc).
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

from src.data.disc_annotation import CONF_LABELS, accuracy_with_ci, conf_bin

GRID = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]


def analyse(ann: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ann = ann.copy()
    ann["conf_bin"] = conf_bin(ann["disc_confidence"]).values
    vis = ann[ann["annotation"].isin(["left", "right"])].copy()
    vis["heur_ok"] = vis["disc_side_heuristic"] == vis["annotation"]
    has_eye = vis["eye"].isin(["left", "right"])
    vis["lat_ok"] = np.where(has_eye, vis["eye"] == vis["annotation"], np.nan)

    confusion = pd.crosstab(ann["annotation"], ann["disc_side_heuristic"]).rename_axis(
        index="annotation", columns="heuristic")
    summary = {"n_annotated": int(len(ann)), "n_not_visible": int((ann["annotation"] == "not_visible").sum()),
               "heuristic": accuracy_with_ci(vis["heur_ok"]),
               "laterality_eyepacs": accuracy_with_ci(vis.loc[has_eye, "lat_ok"].astype(bool)),
               "annotators": sorted(ann.get("annotator", pd.Series(dtype=str)).dropna().astype(str).unique())}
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations", default="data/disc_side_annotations.csv")
    ap.add_argument("--out", default="results/disc_validation")
    a = ap.parse_args()
    root = _bootstrap.ROOT
    ann = pd.read_csv(root / a.annotations, dtype={"image_id": str})
    summary, by_bin, thresholds, confusion = analyse(ann)
    out = Path(a.out)
    out = out if out.is_absolute() else root / out
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8")
    by_bin.to_csv(out / "by_bin.csv", index=False, lineterminator="\n")
    thresholds.to_csv(out / "thresholds.csv", index=False, lineterminator="\n")
    confusion.to_csv(out / "confusion.csv", lineterminator="\n")
    print(json.dumps(summary, indent=2, default=float))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
