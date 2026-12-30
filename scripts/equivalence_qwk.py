#!/usr/bin/env python
"""Equivalence of the internal QWK, A4 vs the other 11 configurations (deviation D7).

    python scripts/equivalence_qwk.py --runs-dir results/runs --seeds 42 43 44 45 46 --n-boot 20000 --out <csv>

Rules: results/localization_ddr/PROTOCOL.md, block C. The 90 % CI must lie within +-0.05 with the two-level bootstrap
(patients within grade strata x seeds, as D1) and with the few-seed t version, whose sampling variance is that of the
patient bootstrap with the seeds fixed.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from localization_idrid import ABLATION_COMPARATORS, BASELINE_COMPARATORS
from src.evaluation.small_sample import equivalence, variance_t
from src.evaluation.statistical_tests import PatientBootstrap

MARGIN = 0.05
K = 5
W = (np.arange(K)[:, None] - np.arange(K)[None, :]) ** 2 / (K - 1) ** 2


def qwk_counts(cm: np.ndarray) -> np.ndarray:
    """Quadratic weighted kappa of [..., 5, 5] confusion matrices."""
    n = cm.sum((-1, -2))
    exp = cm.sum(-1)[..., :, None] * cm.sum(-2)[..., None, :] / n[..., None, None]
    return 1 - (W * cm).sum((-1, -2)) / (W * exp).sum((-1, -2))


def qwk_replicates(y, pred, replicates) -> np.ndarray:
    code = np.asarray(y) * K + np.asarray(pred)
    return qwk_counts(np.stack([np.bincount(code[ix], minlength=K * K) for ix in replicates])
                      .reshape(-1, K, K).astype(float))


def analyse(runs_dir: Path, seeds, n_boot: int, seed: int = 2026) -> pd.DataFrame:
    families = [("equiv-qwk-baselines", BASELINE_COMPARATORS), ("equiv-qwk-ablation", ABLATION_COMPARATORS)]
    configs = ["A4", *BASELINE_COMPARATORS, *ABLATION_COMPARATORS]
    design, ref, rep, point = None, None, {}, {}
    for c in configs:
        r, p = [], []
        for s in seeds:
            d = pd.read_csv(runs_dir / f"{c}_s{s}" / "predictions_test.csv", dtype={"image_id": str, "patient_id": str})
            d = d.sort_values("image_id").reset_index(drop=True)
            if ref is None:
                ref = d[["image_id", "grade"]]
                design = PatientBootstrap(d["grade"], d["patient_id"], n_boot, seed)
            elif not d[["image_id", "grade"]].equals(ref):
                raise SystemExit(f"{c}_s{s}: different test images")
            r.append(qwk_replicates(d["grade"], d["pred"], design.replicates))
            p.append(qwk_replicates(d["grade"], d["pred"], [np.arange(len(d))])[0])
        rep[c], point[c] = np.stack(r), np.array(p)
    rng = np.random.default_rng(seed)
    b = np.arange(n_boot)[:, None]
    two = {c: rep[c][rng.integers(len(seeds), size=(n_boot, len(seeds))), b].mean(1) for c in configs}
    rows = []
    for fam, comps in families:
        for c in comps:
            diff = float(point["A4"].mean() - point[c].mean())
            var = float((rep["A4"].mean(0) - rep[c].mean(0)).var(ddof=1))
            t = variance_t(diff, var, design.n_patients - 1, point["A4"], point[c])
            rows.append({"family": fam, "endpoint": "qwk", "group_a": "A4", "group_b": c,
                         "estimate_a": point["A4"].mean(), "estimate_b": point[c].mean(), "difference": diff, **t,
                         **equivalence(two["A4"] - two[c], t["t_ci90_low"], t["t_ci90_high"], MARGIN),
                         "n_boot": n_boot, "seeds": " ".join(map(str, seeds))})
    df = pd.DataFrame(rows)
    df["family_equivalent"] = df.groupby("family")["equivalent"].transform("all")
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--seeds", nargs="+", type=int, required=True)
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = analyse(_bootstrap.ROOT / a.runs_dir, a.seeds, a.n_boot)
    out = _bootstrap.ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df[["family", "group_b", "difference", "boot_ci90_low", "boot_ci90_high", "t_ci90_low", "t_ci90_high",
              "min_margin", "equivalent"]].round(4).to_string())


if __name__ == "__main__":
    sys.exit(main())
