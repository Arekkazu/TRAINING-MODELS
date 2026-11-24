"""Stratified sampling, storage and (re-weighted) accuracy for the manual
optic-disc-side annotation.

The sample over-represents rare confidence bins on purpose (equal allocation per
stratum); population accuracy must therefore be RE-WEIGHTED by the stratum sizes
of the manifest it refers to (``weighted_accuracy``), never read off the raw sample.
"""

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
               "conf_bin", "annotation", "annotator", "protocol", "timestamp"]
PROTOCOL = "blind_v2"  # v2: no image_id / laterality shown during annotation
STRATUM = ["source", "grade", "conf_bin"]


def conf_bin(conf) -> pd.Series:
    return pd.cut(pd.Series(conf, dtype=float), CONF_BINS, labels=CONF_LABELS, right=False).astype(str)


def stratified_sample(df: pd.DataFrame, n: int = 240, seed: int = 42,
                      exclude_ids=()) -> pd.DataFrame:
    """Sample >= n images stratified by source x grade x confidence bin.

    Every non-empty stratum gets ceil(n / n_strata) images (or all of them if it
    is smaller); the remainder up to n is drawn at random from the unsampled
    images. The order is shuffled (seeded) so annotation is not grouped by stratum.
    """
    df = df.drop_duplicates("image_id").copy()
    df = df[~df["image_id"].astype(str).isin(set(map(str, exclude_ids)))]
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
        rec.update(annotation=label, annotator=self.annotator, protocol=PROTOCOL,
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


def weighted_accuracy(vis: pd.DataFrame, pool: pd.DataFrame, correct_col: str = "heur_ok",
                      n_boot: int = 2000, seed: int = 2026) -> dict:
    """Accuracy re-weighted to the population ``pool`` (a manifest).

    Strata = source x grade x confidence bin of the SAMPLING DESIGN, i.e. the v1
    heuristic confidence (pool column ``disc_confidence_v1`` when present, the
    annotation file's ``conf_bin``). ``correct_col`` may be 0/1 or a score in [0, 1].
    acc_w = sum_s N_s acc_s / sum_s N_s over
    the pool strata that have at least one annotated (visible) image; ``coverage`` is
    the fraction of the pool in those strata. 95 % CI: stratified bootstrap
    (resampling the annotated images within each stratum), percentile.
    """
    pool = pool.copy()
    conf_col = "disc_confidence_v1" if "disc_confidence_v1" in pool else "disc_confidence"
    pool["conf_bin"] = conf_bin(pool[conf_col]).values
    n_pool = pool.groupby(STRATUM).size().rename("N")
    v = vis.copy()
    if "conf_bin" not in v or v["conf_bin"].isna().any():
        v["conf_bin"] = conf_bin(v["disc_confidence"]).values
    v = v[v["image_id"].astype(str).isin(set(pool["image_id"].astype(str)))]
    groups = {k: g[correct_col].astype(float).to_numpy() for k, g in v.groupby(STRATUM)}
    keys = [k for k in groups if k in n_pool.index]
    if not keys:
        return {"n_annotated_in_pool": 0, "accuracy_weighted": float("nan"), "ci95_low": float("nan"),
                "ci95_high": float("nan"), "coverage": 0.0}
    w = np.array([n_pool[k] for k in keys], float)
    acc = np.array([groups[k].mean() for k in keys])
    point = float((w * acc).sum() / w.sum())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        a = np.array([rng.choice(groups[k], size=len(groups[k]), replace=True).mean() for k in keys])
        boots[b] = (w * a).sum() / w.sum()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_annotated_in_pool": int(sum(len(groups[k]) for k in keys)), "n_pool": int(n_pool.sum()),
            "accuracy_weighted": point, "ci95_low": float(lo), "ci95_high": float(hi),
            "coverage": float(w.sum() / n_pool.sum()), "n_strata": len(keys),
            "method": "post-stratified by source x grade x confidence bin; stratified bootstrap CI"}
