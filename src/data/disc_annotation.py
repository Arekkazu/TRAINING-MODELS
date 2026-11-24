"""Stratified sampling and storage for the manual optic-disc-side annotation."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CONF_BINS = [0.0, 0.1, 0.3, 0.6, 0.95, 1.0000001]
CONF_LABELS = ["[0,0.1)", "[0.1,0.3)", "[0.3,0.6)", "[0.6,0.95)", "[0.95,1]"]
LABELS = ("left", "right", "not_visible")
ANN_COLUMNS = ["image_id", "source", "grade", "eye", "disc_side_heuristic", "disc_confidence",
               "conf_bin", "annotation", "annotator", "timestamp"]


def conf_bin(conf) -> pd.Series:
    return pd.cut(pd.Series(conf, dtype=float), CONF_BINS, labels=CONF_LABELS, right=False).astype(str)


def stratified_sample(df: pd.DataFrame, n: int = 240, seed: int = 42) -> pd.DataFrame:
    """Sample >= n images stratified by source x grade x confidence bin.

    Every non-empty stratum gets ceil(n / n_strata) images (or all of them if it
    is smaller); the remainder up to n is drawn at random from the unsampled
    images. The order is shuffled (seeded) so annotation is not grouped by stratum.
    """
    df = df.drop_duplicates("image_id").copy()
    df["conf_bin"] = conf_bin(df["disc_confidence"]).values
    groups = list(df.groupby(["source", "grade", "conf_bin"], sort=True))
    k = math.ceil(n / max(1, len(groups)))
    parts = [g.sample(n=min(len(g), k), random_state=seed) for _, g in groups]
    sample = pd.concat(parts)
    if len(sample) < n:
        rest = df.drop(index=sample.index)
        sample = pd.concat([sample, rest.sample(n=min(len(rest), n - len(sample)), random_state=seed)])
    return sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)


class AnnotationStore:
    """CSV-backed annotations; saved after every change so a session can resume."""

    def __init__(self, path: str | Path, annotator: str = "unknown"):
        self.path = Path(path)
        self.annotator = annotator
        if self.path.exists():
            self.df = pd.read_csv(self.path, dtype={"image_id": str})
        else:
            self.df = pd.DataFrame(columns=ANN_COLUMNS)
        self.history: list[str] = []

    def done(self) -> set[str]:
        return set(self.df["image_id"].astype(str))

    def add(self, row: pd.Series, label: str) -> None:
        if label not in LABELS:
            raise ValueError(label)
        rec = {c: row.get(c) for c in ANN_COLUMNS if c in row}
        rec.update(annotation=label, annotator=self.annotator,
                   timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.df = pd.concat([self.df[self.df["image_id"] != rec["image_id"]], pd.DataFrame([rec])],
                            ignore_index=True)
        self.history.append(str(rec["image_id"]))
        self.save()

    def undo(self) -> str | None:
        if not self.history:
            return None
        iid = self.history.pop()
        self.df = self.df[self.df["image_id"] != iid].reset_index(drop=True)
        self.save()
        return iid

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.df.reindex(columns=ANN_COLUMNS).to_csv(self.path, index=False, lineterminator="\n")


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def accuracy_with_ci(correct) -> dict:
    c = np.asarray(correct, dtype=bool)
    lo, hi = wilson_ci(int(c.sum()), len(c))
    return {"n": int(len(c)), "correct": int(c.sum()),
            "accuracy": float(c.mean()) if len(c) else float("nan"), "ci95_low": lo, "ci95_high": hi}
