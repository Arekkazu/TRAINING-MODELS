#!/usr/bin/env python
"""Lesion localisation on DDR (protocol: results/localization_ddr/PROTOCOL.md, block B).

    python scripts/localization_ddr.py check   --ddr-root <.../lesion_segmentation>   # masks, sizes, hashes
    python scripts/localization_ddr.py hashes  --manifests data/manifest.csv ... --data-roots dataset/... --out f.csv
    python scripts/localization_ddr.py duplicates --others f.csv ...                  # candidates, for visual review
    python scripts/localization_ddr.py prepare --ddr-root ... [--exclude excluded.csv]  # masks at data.image_size
    python scripts/localization_ddr.py run     --exp-dirs results/A4_s42 ... [--workers 8]

DDR (Li et al., 2019) is CC BY-NC-SA 4.0: images and masks are not redistributed; only numerical scores are versioned.
Preprocessing, masks and metrics are those of scripts/localization_idrid.py, without the optic-disc endpoint, with
only the Grad-CAM of the most probable DR class, and with a corrected field-of-view crop where the training crop keeps
background (``ddr_bbox``; manifest column crop_corrected). Statistics: scripts/localization_seed_bootstrap.py --dataset ddr.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from localization_idrid import (LESION_UNION, TOL_PX_AT_1024, _abs, _atomic_csv, _atomic_json, _config_seed,
                                _git_commit, _sidecar_ok)

OUT = "results/localization_ddr"
LOCAL = "data/local/ddr"
SPLITS = {"train": "label", "valid": "segmentation label", "test": "label"}


def ddr_files(root: Path) -> pd.DataFrame:
    rows = []
    for split, lab in SPLITS.items():
        for p in sorted((root / split / "image").glob("*.jpg")):
            rows.append({"image_id": p.stem, "ddr_split": split, "rel_path": p.relative_to(root).as_posix(),
                         **{f"mask_{k}": f"{split}/{lab}/{k}/{p.stem}.tif" for k in LESION_UNION}})
    df = pd.DataFrame(rows)
    if df["image_id"].duplicated().any():
        raise SystemExit(f"repeated image names: {df[df['image_id'].duplicated()]['image_id'].tolist()}")
    return df


def read_raw_mask(path: Path) -> np.ndarray:
    import cv2
    m = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise IOError(path)
    return m[..., :3].max(axis=2) if m.ndim == 3 else m


def ddr_bbox(img_rgb: np.ndarray, tol: float = 0.02):
    """FOV box for DDR, whose background is often not black or carries bright specks, so that the fixed threshold
    of src/data/io.fov_bbox keeps (part of) the background. The threshold is set between the corner level and the
    central level and only the largest component is kept. When every side is within ``tol`` of the training
    pipeline's box, that box is returned unchanged. Returns (box, corrected)."""
    import cv2
    from src.data.io import fov_bbox
    h, w = img_rgb.shape[:2]
    old = fov_bbox(img_rgb)
    f = 512.0 / w
    g = cv2.resize(img_rgb, (512, int(round(h * f))), interpolation=cv2.INTER_AREA).max(axis=2)
    H, k = g.shape[0], 17
    corner = float(np.median(np.concatenate([g[:k, :k], g[:k, -k:], g[-k:, :k], g[-k:, -k:]], axis=None)))
    centre = float(np.median(g[H // 3:2 * H // 3, 170:342]))
    if corner > 40 or centre - corner < 20:              # retina up to the corners: nothing to correct
        return old, False
    m = (cv2.medianBlur(g, 5) > corner + max(10.0, 0.12 * (centre - corner))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n < 2:
        return old, False
    x, y, bw, bh = st[1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])), :4]
    new = (max(old[0], int(x / f)), max(old[1], int(y / f)),
           min(old[2], int(np.ceil((x + bw) / f))), min(old[3], int(np.ceil((y + bh) / f))))
    if max(abs(new[0] - old[0]) / w, abs(new[2] - old[2]) / w, abs(new[1] - old[1]) / h,
           abs(new[3] - old[3]) / h) <= tol:
        return old, False
    return new, True


def phash64(img_rgb: np.ndarray) -> str:
    """64-bit perceptual hash (DCT, 8x8 low frequencies) of the FOV-cropped grey image."""
    import cv2
    from src.data.io import crop_and_resize
    g = cv2.cvtColor(crop_and_resize(img_rgb, (32, 32), bbox=ddr_bbox(img_rgb)[0]), cv2.COLOR_RGB2GRAY).astype(np.float32)
    c = cv2.dct(g)[:8, :8].ravel()
    bits = c > np.median(c[1:])
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def vessel_feature(img_rgb: np.ndarray, n: int = 192) -> np.ndarray:
    """Unit-norm band-pass green channel in a central ring (0.08-0.3 n): copies of one photograph correlate
    strongly and different photographs do not. Only used to rank duplicate candidates for the visual review."""
    import cv2
    from src.data.io import crop_and_resize
    g = crop_and_resize(img_rgb, (n, n), bbox=ddr_bbox(img_rgb)[0])[..., 1].astype(np.float32)
    g = cv2.GaussianBlur(g, (0, 0), 1.5) - cv2.GaussianBlur(g, (0, 0), 6)
    rad = np.hypot(*(np.mgrid[:n, :n] - (n - 1) / 2))
    v = g[(rad < 0.3 * n) & (rad > 0.08 * n)]            # the centre holds a lens reflection common to one camera
    v = v - v.mean()
    return (v / (np.linalg.norm(v) + 1e-9)).astype(np.float32)


def keypoints(img_rgb: np.ndarray, n: int = 640):
    """SIFT keypoints of the contrast-enhanced green channel inside the FOV (for confirming duplicates)."""
    import cv2
    from src.data.io import crop_and_resize
    g = crop_and_resize(img_rgb, (n, n), bbox=ddr_bbox(img_rgb)[0])[..., 1]
    g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.GaussianBlur(g, (0, 0), 1.0))
    m = (np.hypot(*(np.mgrid[:n, :n] - (n - 1) / 2)) < 0.44 * n).astype(np.uint8)
    kp, des = cv2.SIFT_create(1200, contrastThreshold=0.02).detectAndCompute(g, m)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), des


def matched_points(a, b) -> int:
    """Keypoints that agree with one similarity transform: large when both images show the same retina."""
    import cv2
    if a[1] is None or b[1] is None or min(len(a[0]), len(b[0])) < 8:
        return 0
    cv2.setRNGSeed(0)
    good = [m[0] for m in cv2.BFMatcher().knnMatch(a[1], b[1], k=2)
            if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 5:
        return 0
    M, inl = cv2.estimateAffinePartial2D(a[0][[g.queryIdx for g in good]], b[0][[g.trainIdx for g in good]],
                                         method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if M is None or not 0.5 < np.hypot(M[0, 0], M[1, 0]) < 2.0:
        return 0
    return int(inl.sum())


def _keypoints_path(path):
    import cv2
    from src.data.io import read_rgb
    cv2.setNumThreads(1)
    return keypoints(read_rgb(path))


def _match_job(args):
    import cv2
    cv2.setNumThreads(1)
    return matched_points(*args)


def _hash_one(path):
    import cv2
    from src.data.io import read_rgb
    cv2.setNumThreads(1)
    img = read_rgb(path)
    return hashlib.sha1(Path(path).read_bytes()).hexdigest(), phash64(img), vessel_feature(img)


def _check_one(args):
    import cv2
    root, rec = args
    cv2.setNumThreads(1)
    from src.data.io import read_rgb
    out = {"image_id": rec["image_id"], "problem": ""}
    img = read_rgb(Path(root) / rec["rel_path"])
    out["height"], out["width"] = img.shape[:2]
    any_px = 0
    for k in LESION_UNION:
        try:
            m = read_raw_mask(Path(root) / rec[f"mask_{k}"])
        except (OSError, IOError):
            out["problem"] += f"{k}:unreadable "
            continue
        if m.shape[:2] != img.shape[:2]:
            out["problem"] += f"{k}:size{m.shape[:2]} "
        if len(np.unique(m)) > 2:
            out["problem"] += f"{k}:not-binary "
        out[f"px_{k}"] = int((m > 0).sum())
        any_px += out[f"px_{k}"]
    out["lesion_px"] = any_px
    out["sha1"], out["phash"], out["_feat"] = _hash_one(Path(root) / rec["rel_path"])
    return out


def _pool(fn, items, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, items, chunksize=8))


def check(a):
    root = _abs(a.ddr_root)
    df = ddr_files(root)
    res = pd.DataFrame(_pool(_check_one, [(str(root), r) for r in df.to_dict("records")], a.workers))
    out = _abs(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "check.npy", np.stack(res.pop("_feat")))
    df = df.merge(res, on="image_id", validate="one_to_one")
    _atomic_csv(df, out / "check.csv")
    bad = df["problem"] != ""
    print(f"{len(df)} images {df['ddr_split'].value_counts().to_dict()} | with problems {int(bad.sum())} "
          f"({100 * bad.mean():.1f} %) | without lesions {int((df['lesion_px'] == 0).sum())} | sizes "
          f"{df.groupby(['height', 'width']).size().shape[0]}")
    print("images with each lesion:", {k: int((df[f'px_{k}'] > 0).sum()) for k in LESION_UNION})
    if bad.any():
        print(df.loc[bad, ["image_id", "ddr_split", "problem"]].head(20).to_string())


def hashes(a):
    parts = []
    for m, r in zip(a.manifests, a.data_roots, strict=True):
        d = pd.read_csv(_abs(m), dtype={"image_id": str})
        parts.append(pd.DataFrame({"image_id": d["image_id"], "path": [str(_abs(r) / p) for p in d["rel_path"]]}))
    df = pd.concat(parts).drop_duplicates("path").reset_index(drop=True)
    h = _pool(_hash_one, df["path"].tolist(), a.workers)
    df["sha1"], df["phash"] = [x[0] for x in h], [x[1] for x in h]
    _abs(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(_abs(a.out).with_suffix(".npy"), np.stack([x[2] for x in h]))
    _atomic_csv(df, _abs(a.out))
    print(f"{len(df)} hashes -> {a.out}")


def _bits(col) -> np.ndarray:
    v = np.array([int(x, 16) for x in col], dtype=np.uint64)
    return np.unpackbits(v.byteswap().view(np.uint8).reshape(-1, 8), axis=1).astype(np.int16)


def duplicate_pairs(ddr: pd.DataFrame, other: pd.DataFrame, within: bool, max_dist: int = 6,
                    corr: np.ndarray | None = None, min_corr: float = 0.5) -> pd.DataFrame:
    """Candidates: hash distance <= max_dist or equal SHA-1 (protocol), plus, as an extra net, any pair whose
    vessel-feature correlation reaches min_corr whatever its hash distance."""
    A, B = _bits(ddr["phash"]), _bits(other["phash"])
    dist = (A[:, None, :] != B[None, :, :]).sum(2) if len(B) < 2000 else np.vstack(
        [(row != B).sum(1) for row in A])
    same = ddr["sha1"].to_numpy()[:, None] == other["sha1"].to_numpy()[None, :]
    hit = (dist <= max_dist) | same
    if corr is not None:
        hit |= corr >= min_corr
    if within:
        hit &= np.triu(np.ones_like(hit), 1).astype(bool)
    i, j = np.nonzero(hit)
    return pd.DataFrame({"ddr_id": ddr["image_id"].to_numpy()[i], "other_id": other["image_id"].to_numpy()[j],
                         "distance": dist[i, j], "same_sha1": same[i, j], "within_ddr": within,
                         "corr": corr[i, j] if corr is not None else np.nan})


def duplicates(a):
    out = _abs(a.out)
    ddr = pd.read_csv(out / "check.csv", dtype={"image_id": str, "phash": str})
    F = np.load(out / "check.npy")
    parts = [duplicate_pairs(ddr, ddr, True, corr=F @ F.T)]
    for f in a.others:
        o = pd.read_csv(_abs(f), dtype={"image_id": str, "phash": str})
        parts.append(duplicate_pairs(ddr, o, False, corr=F @ np.load(_abs(f).with_suffix(".npy")).T)
                     .assign(source=Path(f).stem))
    d = pd.concat(parts, ignore_index=True)
    root = _abs(a.ddr_root)
    path = {("ddr", i): str(root / p) for i, p in zip(ddr["image_id"], ddr["rel_path"])}
    for f in a.others:
        o = pd.read_csv(_abs(f), dtype={"image_id": str})
        path.update({(Path(f).stem, i): p for i, p in zip(o["image_id"], o["path"])})
    src = d["source"].fillna("ddr") if "source" in d else pd.Series("ddr", index=d.index)
    pairs = [(("ddr", i), (s, j)) for i, s, j in zip(d["ddr_id"], src, d["other_id"])]
    need = sorted({k for p in pairs for k in p})
    with ProcessPoolExecutor(a.workers) as ex:
        K = dict(zip(need, ex.map(_keypoints_path, [path[k] for k in need], chunksize=8)))
        d["matched_points"] = list(ex.map(_match_job, ((K[p], K[q]) for p, q in pairs), chunksize=16))
    d = d.sort_values("matched_points", ascending=False)
    _atomic_csv(d, out / "duplicate_candidates.csv")
    print(f"candidates: {len(d)} | corr >= 0.5: {int((d['corr'] >= 0.5).sum())}, 0.3-0.5: {int(d['corr'].between(0.3, 0.5, inclusive='left').sum())} | exact {int(d['same_sha1'].sum())} | within DDR {int(d['within_ddr'].sum())}")


def _prepare_one(args):
    import cv2
    cv2.setNumThreads(1)
    from src.data.disc_side import HEURISTIC_VERSION, estimate_disc_side_v2
    from src.data.io import crop_and_resize, read_rgb, write_png
    from src.evaluation.quality import fov_mask
    from src.interpretability.localization import downsample_mask
    root, out, rec, size = args
    raw = read_rgb(Path(root) / rec["rel_path"])
    bbox, corrected = ddr_bbox(raw)                      # training pipeline's box unless it kept the background
    proc = crop_and_resize(raw, size, fov_crop=True, bbox=bbox)
    write_png(Path(out) / "images" / f"{rec['image_id']}.png", proc)
    fov = fov_mask(proc)
    masks = {"fov": fov}
    for k in LESION_UNION:
        masks[k] = downsample_mask(read_raw_mask(Path(root) / rec[f"mask_{k}"]) > 0, bbox, size)
    masks["lesions"] = np.logical_or.reduce([masks[k] for k in LESION_UNION])
    np.savez_compressed(Path(out) / "masks" / f"{rec['image_id']}.npz", **masks)
    x0, y0, x1, y1 = bbox
    side, conf = estimate_disc_side_v2(raw[y0:y1, x0:x1] if corrected else raw)
    return {"image_id": rec["image_id"], "rel_path": f"images/{rec['image_id']}.png", "crop_corrected": corrected,
            "fov_share": float(fov.mean()), "ddr_split": rec["ddr_split"], "grade": -1,
            "eye": "unknown", "patient_id": rec["image_id"], "source": "ddr", "disc_side": side,
            "disc_confidence": conf, "disc_heuristic": HEURISTIC_VERSION,
            **{f"area_{k}": float(masks[k][fov].mean()) for k in (*LESION_UNION, "lesions")}}


def prepare(a):
    root, out = _abs(a.ddr_root), _abs(a.out)
    size = tuple(int(v) for v in _bootstrap.compose()["data"]["image_size"])
    df = pd.read_csv(out / "check.csv", dtype={"image_id": str})
    n0 = len(df)
    df = df[(df["problem"].fillna("") == "") & (df["lesion_px"] > 0)]
    if a.exclude:
        ex = pd.read_csv(_abs(a.exclude), dtype={"image_id": str})["image_id"]
        df = df[~df["image_id"].isin(ex)]
    for d in ("masks", "images"):
        (out / d).mkdir(parents=True, exist_ok=True)
    man = pd.DataFrame(_pool(_prepare_one, [(str(root), str(out), r, size) for r in df.to_dict("records")], a.workers))
    empty = man["area_lesions"] == 0                    # lesion pixels only outside the FOV
    man = man[~empty].sort_values("image_id").reset_index(drop=True)
    _atomic_csv(man, out / "manifest.csv")
    mid = hashlib.sha1((out / "manifest.csv").read_bytes()).hexdigest()[:12]
    _atomic_json({"image_size": list(size), "n_images": len(man), "n_source": n0, "n_empty_in_fov": int(empty.sum()),
                  "ddr_root": str(root), "masks_id": mid}, out / "meta.json")
    print(f"{len(man)} of {n0} images -> {out} | masks_id {mid} | lesion area median {man['area_lesions'].median():.4f}")


# ---------------------------------------------------------------------------- run
def metric_row(sal, masks, tol_px) -> dict:
    """Same values as localization_idrid._metric_row (checked in tests), without optic-disc columns."""
    from scipy.stats import rankdata
    from src.interpretability.localization import localization_metrics, normalize_in
    fov = masks["fov"]
    v = np.asarray(sal)[fov]
    constant = bool(np.ptp(v) == 0) if v.size else True
    sal = np.ones(fov.shape) if constant else normalize_in(sal, fov)
    rec = {"map_constant": constant}
    rec.update({f"{k}_lesions": x for k, x in localization_metrics(sal, masks["lesions"], fov, tol_px=tol_px).items()})
    r = rankdata(np.asarray(sal, np.float64)[fov])
    for k in LESION_UNION:
        y = masks[k][fov]
        n1, n0 = int(y.sum()), int((~y).sum())
        rec[f"auroc_{k}"] = float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)) if n1 and n0 else np.nan
    return rec


def _score(args):
    path, sal, tol_px, base = args
    with np.load(path) as z:
        masks = {k: z[k] for k in z.files}
    return {**base, **metric_row(sal, masks, tol_px)}


def run(a):
    import torch
    from torch.utils.data import DataLoader
    from _exp import load_experiment
    from src.anatomical_maps import PriorBank, PriorParams
    from src.data.dataset import build_dataset
    from src.interpretability.gradcam import GradCAM

    ddr, out = _abs(a.ddr_dir), _abs(a.out)
    if a.limit and out.resolve() == _abs(OUT).resolve():
        raise SystemExit("--limit (pilot) is not allowed in the default output folder; pass --out elsewhere")
    meta = json.loads((ddr / "meta.json").read_text(encoding="utf-8"))
    man = pd.read_csv(ddr / "manifest.csv", dtype={"image_id": str, "patient_id": str})
    man = man.head(a.limit) if a.limit else man
    size = tuple(meta["image_size"])
    tol = int(round(TOL_PX_AT_1024 * size[1] / 1024))
    (out / "per_image").mkdir(parents=True, exist_ok=True)
    base_meta = {"image_size": list(size), "masks_id": meta["masks_id"], "n_images": len(man), "tol_px": tol}
    commit = _git_commit()
    npz = {i: str(ddr / "masks" / f"{i}.npz") for i in man["image_id"]}

    with ProcessPoolExecutor(a.workers) as ex:
        ref = out / "per_image" / "reference.csv"
        if not _sidecar_ok(ref, base_meta):
            params = PriorParams.from_cfg(_bootstrap.compose().get("prior"))
            banks = {"prior_anatomical": PriorBank("anatomical", *size, params=params),
                     "prior_centered": PriorBank("centered_gaussian", *size, params=params)}
            jobs = ((npz[r.image_id], b(r.disc_side) if b else np.ones(size, np.float32), tol,
                     {"exp": "reference", "config": n, "seed": -1, "image_id": r.image_id, "map": "reference"})
                    for r in man.itertuples(index=False) for n, b in [*banks.items(), ("uniform", None)])
            _atomic_csv(pd.DataFrame(list(ex.map(_score, jobs))), ref)
            _atomic_json({**base_meta, "git_commit": commit}, ref.with_suffix(".json"))
        for e in a.exp_dirs:
            name, st = Path(e).name, (_abs(e) / "best.ckpt").stat()
            expect = {**base_meta, "checkpoint_size": st.st_size, "checkpoint_mtime": int(st.st_mtime)}
            dst = out / "per_image" / f"{name}.csv"
            if _sidecar_ok(dst, expect):
                print(f"[skip] {name}", flush=True)
                continue
            _, cfg, model, _, dev = load_experiment(e, a.device)
            if tuple(cfg.data.image_size) != size and not a.limit:
                raise SystemExit(f"{name}: image_size {list(cfg.data.image_size)} != {list(size)}")
            cfg.data.image_size = list(size)
            ds = build_dataset(cfg, "test", _bootstrap.ROOT, train=False, df=man.copy(), data_root=ddr)
            ds.fov_crop = False                          # prepare() already cropped and resized (lossless PNG)
            config, seed = _config_seed(name)
            cam_fn, fut = GradCAM(model, model.gradcam_layer), []
            try:
                for item in DataLoader(ds, batch_size=None, num_workers=a.loader_workers):
                    i = int(item["index"])
                    iid = ds.df.iloc[i]["image_id"]
                    x, p = item["image"][None].to(dev), item["prior"][None].to(dev)
                    with torch.no_grad():
                        probs = torch.softmax(model(x, p)[0].float(), 1)[0].cpu().numpy()
                    t_dr = 1 + int(probs[1:].argmax())
                    cam = cam_fn(x, p, t_dr)[0]
                    base = {"exp": name, "config": config, "seed": seed, "image_id": iid, "pred": int(probs.argmax()),
                            "p_dr": float(1 - probs[0]), **{f"prob_{k}": float(v) for k, v in enumerate(probs)},
                            "map": "gradcam_dr", "target": t_dr}
                    fut.append(ex.submit(_score, (npz[iid], cam, tol, base)))
            finally:
                cam_fn.remove()
            df = pd.DataFrame([f.result() for f in fut])
            _atomic_csv(df, dst)
            _atomic_json({**expect, "git_commit": commit, "exp_dir": str(e)}, dst.with_suffix(".json"))
            # scores are deliberately not printed: nothing is compared until every run is finished
            print(f"[done] {name}: {len(df)} images | constant maps {int(df['map_constant'].sum())}", flush=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--ddr-root", required=True)
    h = sub.add_parser("hashes")
    h.add_argument("--manifests", nargs="+", required=True)
    h.add_argument("--data-roots", nargs="+", required=True)
    d = sub.add_parser("duplicates")
    d.add_argument("--others", nargs="*", default=[])
    d.add_argument("--ddr-root", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--ddr-root", required=True)
    p.add_argument("--exclude", default=None, help="CSV with image_id: duplicates confirmed visually")
    r = sub.add_parser("run")
    r.add_argument("--exp-dirs", nargs="+", required=True)
    r.add_argument("--ddr-dir", default=LOCAL)
    r.add_argument("--device", default=None)
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--loader-workers", type=int, default=4)
    h.add_argument("--out", required=True)
    for q in (c, d, p):
        q.add_argument("--out", default=LOCAL)
    r.add_argument("--out", default=OUT)
    for q in (c, h, d, p, r):
        q.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    {"check": check, "hashes": hashes, "duplicates": duplicates, "prepare": prepare, "run": run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
