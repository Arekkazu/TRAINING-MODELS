#!/usr/bin/env python
"""Build the patient-grouped split manifest ``data/manifest.csv``.

Source pool: ``dataset/fused_dataset/{0..4}/`` with
  * EyePACS  ``<patient>_<left|right>.jpeg``
  * APTOS    ``ap_<hash>.png``           (1 image = 1 patient, laterality unknown)
  * offline augmented copies ``*_augNNNN.*``  -> EXCLUDED

Steps
 1. parse file names, drop ``_aug`` copies and unrecognised names;
 2. remove exact duplicates (sha1): same grade -> keep one (EyePACS first),
    conflicting grades -> drop all copies;
 3. sample ``--per-class`` images per grade (seed 42);
 4. patient-grouped, grade-stratified 70/15/15 split (with --anchor-manifest, patients
    already in that manifest keep their split and only the new ones are split) with
    ``StratifiedGroupKFold(n_splits=20)``: folds 0-2 -> test, 3-5 -> val, rest -> train;
 5. optic-disc side (``disc_side``, used to place the prior): from the image
    heuristic ``estimate_disc_side`` for every image (default), or from the
    EyePACS file-name laterality (``--disc-side-from laterality``; right eye ->
    disc on the right of the image). Agreement between both is reported;
 6. assert zero patients shared between splits and write the manifest plus a
    ``split x grade x source`` count table.

Usage:
    python split_dataset.py                       # defaults below
    python split_dataset.py --sources eyepacs     # EyePACS-only variant
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.disc_side import estimate_disc_side_v2

ROOT = Path(__file__).resolve().parent
RE_EYEPACS = re.compile(r"^(\d+)_(left|right)\.jpe?g$", re.IGNORECASE)
RE_APTOS = re.compile(r"^ap_([0-9a-f]+)\.png$", re.IGNORECASE)
RE_AUG = re.compile(r"_aug\d+", re.IGNORECASE)
COLUMNS = ["image_id", "rel_path", "source", "patient_id", "eye", "eye_estimated",
           "disc_side", "disc_side_heuristic", "disc_confidence", "disc_side_heuristic_v1",
           "disc_confidence_v1", "grade", "split", "sha1"]


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rgb(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # unicode-safe on Windows
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def estimate_disc_side(img_rgb: np.ndarray, work_width: int = 256) -> tuple[str, float]:
    """Heuristic optic-disc side: brightest disc-sized blob after strong smoothing.

    The image is downscaled to ``work_width`` px, cropped to the field of view
    (FOV), and the green channel is band-pass filtered (difference of Gaussians,
    sigma 3 % and 20 % of the FOV width) so that the optic disc (a compact bright
    blob) dominates over broad illumination gradients and rim glare. The arg-max
    is searched inside the slightly eroded FOV and within the central vertical
    band |y - cy| < 0.3 * FOV height (the disc lies close to the horizontal
    midline). Returns (side, confidence) where confidence is the horizontal
    offset of the maximum from the FOV centre relative to half the FOV width.
    """
    h, w = img_rgb.shape[:2]
    scale = work_width / float(w)
    small = cv2.resize(img_rgb, (work_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    mask = small.max(axis=2) > 15
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return "right", 0.0
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    green = small[y0:y1, x0:x1, 1].astype(np.float32)
    m = mask[y0:y1, x0:x1].astype(np.uint8)
    fh, fw = green.shape
    k = max(3, int(0.02 * fw) | 1)
    m = cv2.erode(m, np.ones((k, k), np.uint8))
    dog = cv2.GaussianBlur(green, (0, 0), 0.03 * fw) - cv2.GaussianBlur(green, (0, 0), 0.20 * fw)
    band = np.abs(np.arange(fh)[:, None] - fh / 2.0) < 0.3 * fh
    dog[(m == 0) | ~band] = -np.inf
    _, xmax = np.unravel_index(int(np.argmax(dog)), dog.shape)
    cx = fw / 2.0
    side = "right" if xmax >= cx else "left"
    return side, float(min(1.0, abs(xmax - cx) / cx))


def scan_pool(data_root: Path):
    rows, excluded = [], defaultdict(int)
    for grade in range(5):
        d = data_root / str(grade)
        if not d.is_dir():
            raise FileNotFoundError(d)
        for p in sorted(d.iterdir()):
            name = p.name
            if RE_AUG.search(name):
                excluded["aug"] += 1
                continue
            m = RE_EYEPACS.match(name)
            if m:
                rows.append(dict(image_id=p.stem, rel_path=f"{grade}/{name}", source="eyepacs",
                                 patient_id=f"eyepacs_{m.group(1)}", eye=m.group(2).lower(),
                                 grade=grade, size=p.stat().st_size))
                continue
            m = RE_APTOS.match(name)
            if m:
                rows.append(dict(image_id=p.stem, rel_path=f"{grade}/{name}", source="aptos",
                                 patient_id=f"aptos_{m.group(1).lower()}", eye="unknown",
                                 grade=grade, size=p.stat().st_size))
                continue
            excluded["unrecognised"] += 1
    return pd.DataFrame(rows), dict(excluded)


def remove_exact_duplicates(df: pd.DataFrame, data_root: Path):
    """Hash only files whose byte size collides (an exact duplicate must share size)."""
    df = df.copy()
    df["sha1"] = ""
    coll = df.duplicated("size", keep=False)
    for i in df.index[coll]:
        df.at[i, "sha1"] = sha1_of(data_root / df.at[i, "rel_path"])
    hashed = df[coll]
    drop, info = set(), {"duplicate_groups": 0, "kept_one": 0, "dropped_conflicting_grade": 0}
    for _, g in hashed.groupby("sha1"):
        if len(g) < 2:
            continue
        info["duplicate_groups"] += 1
        if g["grade"].nunique() > 1:
            drop.update(g.index)
            info["dropped_conflicting_grade"] += len(g)
        else:
            g = g.assign(_o=(g["source"] != "eyepacs").astype(int)).sort_values(["_o", "rel_path"])
            drop.update(g.index[1:])
            info["kept_one"] += 1
    info["removed_images"] = len(drop)
    return df.drop(index=sorted(drop)), info


def assign_splits(df: pd.DataFrame, seed: int, n_splits: int = 20,
                  test_folds=(0, 1, 2), val_folds=(3, 4, 5)) -> pd.Series:
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    split = pd.Series("train", index=df.index)
    for k, (_, test_idx) in enumerate(sgkf.split(df, df["grade"], groups=df["patient_id"])):
        if k in test_folds:
            split.iloc[test_idx] = "test"
        elif k in val_folds:
            split.iloc[test_idx] = "val"
    return split


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default="dataset/fused_dataset")
    ap.add_argument("--out", default="data/manifest.csv")
    ap.add_argument("--summary", default="data/split_summary.csv")
    ap.add_argument("--per-class", type=int, default=708)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sources", nargs="+", default=["eyepacs", "aptos"], choices=["eyepacs", "aptos"])
    ap.add_argument("--anchor-manifest", default=None,
                    help="keep the split of every patient already in this manifest (e.g. build the fused "
                         "sensitivity manifest anchored on data/manifest.csv); only new patients are split")
    ap.add_argument("--disc-side-from", default="heuristic", choices=["heuristic", "laterality"],
                    help="EyePACS disc side: image heuristic (default) or file-name laterality")
    args = ap.parse_args(argv)

    data_root = (ROOT / args.data_root).resolve()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)

    pool, excluded = scan_pool(data_root)
    print(f"[pool] {len(pool)} candidate images; excluded: {excluded}")
    print(pool.groupby(["grade", "source"]).size().unstack(fill_value=0).to_string())
    pool, dup = remove_exact_duplicates(pool, data_root)
    print(f"[dedup] {dup}")
    pool = pool[pool["source"].isin(args.sources)]

    rng = np.random.default_rng(args.seed)
    parts = []
    for grade in range(5):
        cand = pool[pool["grade"] == grade].sort_values("rel_path")
        if len(cand) < args.per_class:
            sys.exit(f"grade {grade}: only {len(cand)} images < {args.per_class}")
        idx = rng.choice(len(cand), size=args.per_class, replace=False)
        parts.append(cand.iloc[np.sort(idx)])
    df = pd.concat(parts).reset_index(drop=True)

    print(f"[hash+disc] processing {len(df)} sampled images ...")
    sha, side_h, conf, side_1, conf_1 = [], [], [], [], []
    for rel in df["rel_path"]:
        p = data_root / rel
        sha.append(sha1_of(p))
        img = read_rgb(p)
        s, c = estimate_disc_side_v2(img)
        side_h.append(s)
        conf.append(round(c, 4))
        s1, c1 = estimate_disc_side(img)  # v1, kept: it defines the annotation strata
        side_1.append(s1)
        conf_1.append(round(c1, 4))
    df["sha1"], df["disc_side_heuristic"], df["disc_confidence"] = sha, side_h, conf
    df["disc_side_heuristic_v1"], df["disc_confidence_v1"] = side_1, conf_1
    assert df["sha1"].is_unique, "duplicate sha1 in the sampled set"

    is_ep = df["source"] == "eyepacs"
    # Standard fundus photograph: right eye -> optic disc on the right of the image.
    # In this pool ~30 % of EyePACS images are mirrored with respect to their
    # laterality label (verified visually), so by default the image heuristic
    # decides the disc side for every image; ``eye`` keeps the file-name label.
    if args.disc_side_from == "laterality":
        df["disc_side"] = np.where(is_ep, df["eye"], df["disc_side_heuristic"])
    else:
        df["disc_side"] = df["disc_side_heuristic"]
    df["eye_estimated"] = np.where(is_ep, df["eye"], df["disc_side_heuristic"])

    if args.anchor_manifest:
        anchor = pd.read_csv(ROOT / args.anchor_manifest, dtype={"patient_id": str})
        a_split = anchor.groupby("patient_id")["split"].first()
        assert (anchor.groupby("patient_id")["split"].nunique() == 1).all()
        anchored = df["patient_id"].isin(a_split.index)
        df["split"] = df["patient_id"].map(a_split)
        free = df.loc[~anchored]
        if len(free):
            df.loc[~anchored, "split"] = assign_splits(free, args.seed).values
        print(f"[anchor] {int(anchored.sum())} images keep the split of {args.anchor_manifest}; "
              f"{int((~anchored).sum())} new images ({free['patient_id'].nunique()} patients) split 70/15/15")
    else:
        df["split"] = assign_splits(df, args.seed)

    # ---- integrity checks ----
    assert not df["image_id"].str.contains("_aug", case=False).any()
    pats = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = pats[a] & pats[b]
        assert not shared, f"{len(shared)} patients shared between {a} and {b}"
    assert (df.groupby("grade").size() == args.per_class).all()

    df = df.sort_values(["split", "grade", "image_id"]).reset_index(drop=True)
    df[COLUMNS].to_csv(out, index=False, lineterminator="\n")

    summary = (df.groupby(["split", "grade", "source"]).size().rename("n").reset_index())
    summary.to_csv(ROOT / args.summary, index=False, lineterminator="\n")

    print(f"\n[manifest] {out.relative_to(ROOT)}: {len(df)} images, "
          f"{df['patient_id'].nunique()} patients; shared patients between splits: 0")
    tab = df.pivot_table(index=["split", "source"], columns="grade", values="image_id",
                         aggfunc="count", fill_value=0)
    tab["total"] = tab.sum(axis=1)
    print(tab.to_string())
    print(df.groupby("split").size().to_string())
    ep = df[df["source"] == "eyepacs"]
    agree = (ep["disc_side_heuristic"] == ep["eye"]).mean() if len(ep) else float("nan")
    print(f"\n[disc heuristic] agreement with EyePACS laterality (right eye -> disc right): "
          f"{agree:.4f} on {len(ep)} images")
    for eye in ("left", "right"):
        sub = ep[ep["eye"] == eye]
        if len(sub):
            print(f"  eye={eye}: heuristic says right in {(sub['disc_side_heuristic'] == 'right').mean():.4f}")
    ap_ = df[df["source"] == "aptos"]
    if len(ap_):
        print(f"[disc heuristic] APTOS: {len(ap_)} images, disc right fraction "
              f"{(ap_['disc_side'] == 'right').mean():.4f}")


if __name__ == "__main__":
    main()
