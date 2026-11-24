#!/usr/bin/env python
"""External validation manifests: APTOS 2019 (Kaggle), one per training manifest.

    python scripts/prepare_external.py --csv /data/aptos2019/train.csv \
        --images /data/aptos2019/train_images [--variants main fused]

Input: ``train.csv`` (``id_code,diagnosis``, grades 0-4) and the original image
folder (``<id_code>.png``). The exclusion depends on what the evaluated model was
trained on (audit v2, N1):

  variant ``main``  (models trained on data/manifest.csv, EyePACS only)
      -> the whole APTOS 2019 set; only images byte-identical (sha1) to a
         manifest image are removed (none expected).
  variant ``fused`` (``fused_*`` models trained on data/manifest_fused.csv)
      -> additionally removes the APTOS images that are in that manifest
         (``aptos_<id_code>``, any split), since the fused model saw them.

In both, exact duplicates inside APTOS 2019 (same sha1) keep the first copy when
the grades agree and drop all copies when they disagree.
Outputs per variant, by default in data/local/ (NOT versioned, so a lab machine
never modifies tracked files; final audit R3): external_aptos_<variant>.csv
(columns as the training
manifests, split = ``external``, source = ``aptos2019``), ``..._excluded.csv``
(id_code, diagnosis, reason, duplicate_of) and a ``.json`` sidecar with counts per
grade and the image root of THIS machine (override with
``scripts/evaluate.py --external-root``). The versioned data/external_aptos_*.csv
are the reference built on the development PC; the new manifest is compared with
it (same image ids and grades expected) and the differences are printed.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from split_dataset import COLUMNS, estimate_disc_side, read_rgb, sha1_of
from src.data.disc_side import estimate_disc_side_v2

VARIANTS = {"main": "data/manifest.csv", "fused": "data/manifest_fused.csv"}


def manifest_exclusions(path: Path) -> tuple[set[str], set[str]]:
    """(APTOS id_codes, sha1s) of a training manifest."""
    if not path.exists():
        raise SystemExit(f"training manifest {path} not found")
    m = pd.read_csv(path, dtype={"patient_id": str, "image_id": str})
    ids = {pid.split("_", 1)[1].lower() for pid in m.loc[m["source"] == "aptos", "patient_id"]}
    return ids, set(m["sha1"].astype(str))


def hash_and_side(labels: pd.DataFrame, images: Path, ext: str) -> pd.DataFrame:
    """sha1, disc side and confidence of every readable APTOS image (computed once)."""
    rows = []
    for r in labels.sort_values("id_code").itertuples():
        iid = str(r.id_code).strip()
        f = images / f"{iid}{ext}"
        rec = {"id_code": iid, "diagnosis": int(r.diagnosis), "file": f, "sha1": None, "side": None,
               "conf": None, "side1": None, "conf1": None, "status": "ok"}
        if not f.exists():
            rec["status"] = "missing_file"
        else:
            rec["sha1"] = sha1_of(f)
            try:
                img = read_rgb(f)
                rec["side"], rec["conf"] = estimate_disc_side_v2(img)
                rec["side1"], rec["conf1"] = estimate_disc_side(img)
            except IOError:
                rec["status"] = "unreadable"
        rows.append(rec)
    return pd.DataFrame(rows)


def build_variant(info: pd.DataFrame, images: Path, excl_ids: set[str], excl_sha: set[str]):
    rows, excluded = [], []
    ok = info[info["status"] == "ok"]
    # duplicates inside APTOS 2019
    dup_drop, dup_of = {}, {}
    for sha, g in ok.groupby("sha1"):
        if len(g) < 2:
            continue
        if g["diagnosis"].nunique() > 1:
            for iid in g["id_code"]:
                dup_drop[iid] = "duplicate_sha1_conflicting_grade"
                dup_of[iid] = ";".join(x for x in g["id_code"] if x != iid)
        else:
            first = sorted(g["id_code"])[0]
            for iid in g["id_code"]:
                if iid != first:
                    dup_drop[iid] = "duplicate_sha1"
                    dup_of[iid] = first
    for r in info.itertuples():
        base = {"id_code": r.id_code, "diagnosis": r.diagnosis, "duplicate_of": ""}
        if r.status != "ok":
            excluded.append(base | {"reason": r.status})
        elif r.id_code.lower() in excl_ids:
            excluded.append(base | {"reason": "in_training_manifest"})
        elif r.sha1 in excl_sha:
            excluded.append(base | {"reason": "sha1_in_training_manifest"})
        elif r.id_code in dup_drop:
            excluded.append(base | {"reason": dup_drop[r.id_code], "duplicate_of": dup_of[r.id_code]})
        else:
            rows.append({"image_id": f"aptos2019_{r.id_code}", "rel_path": Path(r.file).relative_to(images).as_posix(),
                         "source": "aptos2019", "patient_id": f"aptos2019_{r.id_code}", "eye": "unknown",
                         "eye_estimated": r.side, "disc_side": r.side, "disc_side_heuristic": r.side,
                         "disc_confidence": round(float(r.conf), 4), "disc_side_heuristic_v1": r.side1,
                         "disc_confidence_v1": round(float(r.conf1), 4), "grade": int(r.diagnosis),
                         "split": "external", "sha1": r.sha1})
    return (pd.DataFrame(rows, columns=COLUMNS),
            pd.DataFrame(excluded, columns=["id_code", "diagnosis", "reason", "duplicate_of"]))


def portable_root(images: Path) -> str:
    try:
        return Path(os.path.relpath(images, _bootstrap.ROOT)).as_posix()
    except ValueError:  # different drive on Windows
        return images.as_posix()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--train-manifest", nargs="*", default=None,
                    help="override the training manifest of each variant (same order as --variants)")
    ap.add_argument("--out-dir", default="data/local")
    ap.add_argument("--reference-dir", default="data", help="versioned reference manifests to compare with")
    ap.add_argument("--ext", default=".png")
    a = ap.parse_args(argv)
    root = _bootstrap.ROOT
    rp = lambda p: Path(p) if Path(p).is_absolute() else root / p  # noqa: E731
    images = Path(a.images).resolve()
    labels = pd.read_csv(a.csv, dtype={"id_code": str})
    if not {"id_code", "diagnosis"} <= set(labels.columns):
        raise SystemExit(f"{a.csv} must have columns id_code,diagnosis")
    info = hash_and_side(labels, images, a.ext)
    manifests = a.train_manifest or [VARIANTS[v] for v in a.variants]
    for variant, man in zip(a.variants, manifests):
        ids, shas = manifest_exclusions(rp(man))
        df, exc = build_variant(info, images, ids, shas)
        out = rp(a.out_dir) / f"external_aptos_{variant}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, lineterminator="\n")
        exc.to_csv(out.with_name(out.stem + "_excluded.csv"), index=False, lineterminator="\n")
        meta = {"variant": variant, "training_manifest": man, "images_root": portable_root(images),
                "csv": Path(a.csv).name, "n_labels": int(len(labels)), "n_images": int(len(df)),
                "grades": {int(k): int(v) for k, v in df["grade"].value_counts().sort_index().items()},
                "grades_in_csv": {int(k): int(v) for k, v in labels["diagnosis"].value_counts().sort_index().items()},
                "excluded": {k: int(v) for k, v in exc["reason"].value_counts().items()} if len(exc) else {}}
        out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(meta, indent=2))
        ref = rp(a.reference_dir) / f"external_aptos_{variant}.csv"
        if ref.exists() and ref.resolve() != out.resolve():
            r = pd.read_csv(ref, dtype={"image_id": str})
            same_ids = set(r["image_id"]) == set(df["image_id"])
            same_grades = same_ids and (r.set_index("image_id")["grade"].sort_index()
                                        .equals(df.set_index("image_id")["grade"].sort_index()))
            print(f"[reference] {ref.name}: same images {same_ids}, same grades {same_grades} "
                  f"(reference {len(r)}, new {len(df)})")
        missing = set(range(5)) - set(meta["grades"])
        if missing:
            print(f"WARNING: variant {variant} has no images of grade(s) {sorted(missing)}")


if __name__ == "__main__":
    main()
