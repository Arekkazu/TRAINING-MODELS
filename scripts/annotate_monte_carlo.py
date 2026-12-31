#!/usr/bin/env python
"""Monte Carlo interval and decision for the two-level bootstrap p-values of comparisons_all.csv (deviation D6).

    python scripts/annotate_monte_carlo.py results/tables_5seeds/internal results/tables_5seeds/external ...

Writes comparisons_monte_carlo.csv next to each comparisons_all.csv. Rules: results/localization_ddr/PROTOCOL.md, block C.
"""
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from src.evaluation.small_sample import annotate_family


def main(folders):
    for f in folders:
        f = Path(f)
        d = pd.read_csv(f / "comparisons_all.csv")
        two = d["test"].str.startswith("Two-level bootstrap")
        fam = d.loc[two, "family"].unique()
        if (d["family"].isin(fam) & ~two).any():
            raise SystemExit(f"{f}: a family mixes the two-level bootstrap with other tests")
        t = d[two].copy()
        t["n_boot"] = t["resampling_unit"].str.extract(r"B=(\d+)", expand=False).astype(int)
        out = annotate_family(t)
        if not np.allclose(out["p_adjusted"], t["p_adjusted"], equal_nan=True):
            raise SystemExit(f"{f}: Holm values differ from comparisons_all.csv")
        cols = ["family", "family_size", "endpoint", "group_a", "group_b", "estimate_a", "estimate_b", "difference",
                "ci_low", "ci_high", "p_value", "p_mc_low", "p_mc_high", "p_adjusted", "decision", "n_boot",
                "x_n_seeds_a", "x_n_seeds_b"]
        out[cols].to_csv(f / "comparisons_monte_carlo.csv", index=False)
        print(f, out["decision"].value_counts().to_dict())


if __name__ == "__main__":
    main(sys.argv[1:])
