#!/usr/bin/env python
"""External validation manifest: APTOS 2019 (Kaggle) -> data/external_aptos_manifest.csv

    python scripts/prepare_external.py --csv /data/aptos2019/train.csv \
        --images /data/aptos2019/train_images [--out data/external_aptos_manifest.csv]

Input: ``train.csv`` with columns ``id_code,diagnosis`` (grades 0-4) and the image
folder (``<id_code>.png``). Exclusions (written to ``<out>_excluded.csv``):
  * ``in_training_pool``: an image of the training pool has the same APTOS id
    (``ap_<id_code>.*`` anywhere under paths.data_root, i.e. dataset/fused_dataset);
    the pool images were preprocessed, so the id is the reliable key;
  * ``sha1_in_manifest``: byte-identical (sha1) to any image of the training
    manifests (data/manifest.csv, data/manifest_fused.csv);
  * ``duplicate_sha1``: exact duplicate inside APTOS 2019 (first one kept);
  * ``missing_file`` / ``unreadable``.
The optic-disc side is estimated with the same heuristic as split_dataset.py.
Columns follow the training manifests (split = ``external``, source = ``aptos2019``).
A sidecar ``<out>.json`` records the image root and the counts.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from split_dataset import COLUMNS, estimate_disc_side, read_rgb, sha1_of

RE_POOL_APTOS = re.compile(r"^ap_([0-9a-f]+)", re.IGNORECASE)


def pool_aptos_ids(pool_root: Path) -> set[str]:
    if not pool_root.exists():
        return set()
    return {m.group(1).lower() for p in pool_root.rglob("ap_*") if (m := RE_POOL_APTOS.match(p.name))}


def manifest_sha1s(paths) -> set[str]:
    out = set()
    for p in paths:
        p = Path(p)
        if p.exists():
            out |= set(pd.read_csv(p, usecols=["sha1"])["sha1"].astype(str))
    return out


def build(csv_path: Path, images: Path, manifests, pool_root: Path, ext: str = ".png"):
    labels = pd.read_csv(csv_path, dtype={"id_code": str})
    if not {"id_code", "diagnosis"} <= set(labels.columns):
        raise SystemExit(f"{csv_path} must have columns id_code,diagnosis")
    pool_ids = pool_aptos_ids(pool_root)
    train_sha = manifest_sha1s(manifests)
    rows, excluded, seen = [], [], {}
    for r in labels.sort_values("id_code").itertuples():
        iid = str(r.id_code).strip()
        f = images / f"{iid}{ext}"
        base = {"id_code": iid, "diagnosis": int(r.diagnosis)}
        if iid.lower() in pool_ids:
            excluded.append(base | {"reason": "in_training_pool"})
            continue
        if not f.exists():
            excluded.append(base | {"reason": "missing_file"})
            continue
        sha = sha1_of(f)
        if sha in train_sha:
            excluded.append(base | {"reason": "sha1_in_manifest"})
            continue
        if sha in seen:
            excluded.append(base | {"reason": f"duplicate_sha1_of_{seen[sha]}"})
            continue
        try:
            side, conf = estimate_disc_side(read_rgb(f))
        except IOError:
            excluded.append(base | {"reason": "unreadable"})
            continue
        seen[sha] = iid
        rows.append({"image_id": f"aptos2019_{iid}", "rel_path": f.relative_to(images).as_posix(),
                     "source": "aptos2019", "patient_id": f"aptos2019_{iid}", "eye": "unknown",
                     "eye_estimated": side, "disc_side": side, "disc_side_heuristic": side,
                     "disc_confidence": round(conf, 4), "grade": int(r.diagnosis), "split": "external",
                     "sha1": sha})
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df, pd.DataFrame(excluded, columns=["id_code", "diagnosis", "reason"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", default="data/external_aptos_manifest.csv")
    ap.add_argument("--manifests", nargs="*", default=["data/manifest.csv", "data/manifest_fused.csv"])
    ap.add_argument("--pool", default="dataset/fused_dataset")
    ap.add_argument("--ext", default=".png")
    a = ap.parse_args(argv)
    root = _bootstrap.ROOT
    rp = lambda p: Path(p) if Path(p).is_absolute() else root / p  # noqa: E731
    images = Path(a.images).resolve()
    df, exc = build(Path(a.csv), images, [rp(m) for m in a.manifests], rp(a.pool), a.ext)
    out = rp(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    exc.to_csv(out.with_name(out.stem + "_excluded.csv"), index=False, lineterminator="\n")
    info = {"images_root": str(images), "csv": str(Path(a.csv).resolve()), "n_images": len(df),
            "grades": {int(k): int(v) for k, v in df["grade"].value_counts().sort_index().items()},
            "excluded": {k: int(v) for k, v in exc["reason"].value_counts().items()} if len(exc) else {},
            "manifests_checked": a.manifests, "pool_checked": a.pool}
    out.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
