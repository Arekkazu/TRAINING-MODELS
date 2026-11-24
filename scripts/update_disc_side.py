#!/usr/bin/env python
"""Recompute the optic-disc side with heuristic v2 in existing manifests (splits unchanged).

    python scripts/update_disc_side.py [--manifests data/manifest.csv data/manifest_fused.csv
                                        data/external_aptos_main.csv data/external_aptos_fused.csv]

The previous heuristic is kept in disc_side_heuristic_v1 / disc_confidence_v1
(they define the strata of the disc annotation sample); disc_side_heuristic,
disc_confidence and disc_side (and eye_estimated where the eye is unknown) are
replaced by v2. Image roots: dataset/fused_dataset, or the images_root of an
external manifest's JSON sidecar (override with --external-root).
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from split_dataset import COLUMNS
from src.data.disc_side import estimate_disc_side_v2
from src.data.io import read_rgb


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", nargs="+", default=["data/manifest.csv", "data/manifest_fused.csv",
                                                       "data/external_aptos_main.csv",
                                                       "data/external_aptos_fused.csv"])
    ap.add_argument("--data-root", default="dataset/fused_dataset")
    ap.add_argument("--external-root", default=None)
    a = ap.parse_args()
    root = _bootstrap.ROOT
    cache = {}
    for m in a.manifests:
        path = root / m
        if not path.exists():
            print(f"skip {m} (missing)")
            continue
        df = pd.read_csv(path, dtype={"image_id": str, "patient_id": str})
        side_json = path.with_suffix(".json")
        if side_json.exists():
            img_root = Path(a.external_root) if a.external_root else \
                (root / json.loads(side_json.read_text(encoding="utf-8"))["images_root"])
        else:
            img_root = root / a.data_root
        if "disc_side_heuristic_v1" not in df:
            df["disc_side_heuristic_v1"] = df["disc_side_heuristic"]
            df["disc_confidence_v1"] = df["disc_confidence"]
        sides, confs = [], []
        for r in df.itertuples():
            key = (str(img_root), r.rel_path)
            if key not in cache:
                s, c = estimate_disc_side_v2(read_rgb(img_root / r.rel_path))
                cache[key] = (s, round(c, 4))
            sides.append(cache[key][0])
            confs.append(cache[key][1])
        df["disc_side_heuristic"], df["disc_confidence"] = sides, confs
        df["disc_side"] = df["disc_side_heuristic"]
        unknown = ~df["eye"].isin(["left", "right"])
        df.loc[unknown, "eye_estimated"] = df.loc[unknown, "disc_side_heuristic"]
        changed = (df["disc_side_heuristic"] != df["disc_side_heuristic_v1"]).mean()
        df[COLUMNS].to_csv(path, index=False, lineterminator="\n")
        print(f"{m}: {len(df)} images, disc side changed vs v1 in {changed:.3f}")


if __name__ == "__main__":
    main()
