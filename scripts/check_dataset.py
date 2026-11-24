#!/usr/bin/env python
"""Check that every image referenced by the manifests is on this machine.

    python scripts/check_dataset.py [--sha1] [--aptos-images /path/to/aptos2019/train_images]

Checks:
  * training pool: every rel_path of data/manifest.csv and data/manifest_fused.csv
    under dataset/fused_dataset/ (4,684 distinct images); with --sha1 also the
    content (sha1 column of the manifests);
  * external set (only with --aptos-images, or the images_root of an existing
    data/local/external_aptos_main.json): every image of the external manifest.
Exit code 1 with instructions when something is missing.

What to copy to the lab PC (paths relative to the repository root):
  dataset/fused_dataset/{0,1,2,3,4}/   the fused pool (the manifests use <grade>/<file>)
      rsync -av --progress <src>/fused_dataset/ lab:TRAINING-MODELS/dataset/fused_dataset/
  APTOS 2019 train.csv + train_images/ anywhere; pass them as APTOS_CSV / APTOS_IMAGES
      rsync -av --progress <src>/aptos2019/ lab:/data/aptos2019/
Everything else (manifests, norm stats, annotations, disc validation) comes with git.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

HELP = """
Copy the missing data (see scripts/check_dataset.py --help):
  rsync -av --progress <src>/fused_dataset/ <lab>:<repo>/dataset/fused_dataset/
  rsync -av --progress <src>/aptos2019/ <lab>:/data/aptos2019/   # then APTOS_IMAGES=/data/aptos2019/train_images
"""


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(df: pd.DataFrame, root: Path, with_sha1: bool) -> tuple[list, list]:
    missing, wrong = [], []
    for r in df.itertuples():
        p = root / r.rel_path
        if not p.exists():
            missing.append(r.rel_path)
        elif with_sha1 and sha1_of(p) != r.sha1:
            wrong.append(r.rel_path)
    return missing, wrong


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifests", nargs="+", default=["data/manifest.csv", "data/manifest_fused.csv"])
    ap.add_argument("--data-root", default="dataset/fused_dataset")
    ap.add_argument("--aptos-images", default=None)
    ap.add_argument("--external", default="data/external_aptos_main.csv")
    ap.add_argument("--sha1", action="store_true", help="also verify the file contents (slower)")
    a = ap.parse_args(argv)
    root = _bootstrap.ROOT
    ok = True
    pool = pd.concat([pd.read_csv(root / m, dtype={"image_id": str}) for m in a.manifests])
    pool = pool.drop_duplicates("rel_path")
    data_root = root / a.data_root
    missing, wrong = check(pool, data_root, a.sha1)
    print(f"[dataset] {len(pool)} pool images under {a.data_root}: {len(missing)} missing"
          + (f", {len(wrong)} with a different sha1" if a.sha1 else ""))
    if missing or wrong:
        ok = False
        for m in (missing + wrong)[:10]:
            print(f"   e.g. {a.data_root}/{m}")
    aptos = a.aptos_images
    local_json = root / "data" / "local" / "external_aptos_main.json"
    if aptos is None and local_json.exists():
        aptos = str(root / json.loads(local_json.read_text(encoding="utf-8"))["images_root"])
    if aptos:
        ext = pd.read_csv(root / a.external, dtype={"image_id": str})
        miss_e, wrong_e = check(ext, Path(aptos), a.sha1)
        print(f"[external] {len(ext)} APTOS 2019 images under {aptos}: {len(miss_e)} missing"
              + (f", {len(wrong_e)} with a different sha1" if a.sha1 else ""))
        if miss_e or wrong_e:
            ok = False
    else:
        print("[external] not checked (pass --aptos-images, or run prepare_external.py first)")
    if not ok:
        print(HELP)
        sys.exit(1)
    print("[dataset] OK")


if __name__ == "__main__":
    main()
