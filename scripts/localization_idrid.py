#!/usr/bin/env python
"""Lesion localisation of saliency maps on IDRiD (protocol: results/localization_idrid/PROTOCOL.md).

    # 1. masks + manifest at data.image_size (no model; minutes)
    python scripts/localization_idrid.py prepare --idrid-root dataset/idrid [--out data/local/idrid]
    # 2. Grad-CAM / attention / reference maps per experiment (GPU; resumable per experiment)
    python scripts/localization_idrid.py run --exp-dirs results/A0_s42 results/A4_s42 ... \
        [--idrid-dir data/local/idrid] [--out results/localization_idrid] [--save-maps results/A4_s42]
    # 3. statistics and tables (refuses an incomplete design unless --allow-incomplete)
    python scripts/localization_idrid.py analyze [--out results/localization_idrid]

``--idrid-root`` is the folder "A. Segmentation" of IDRiD (CC BY 4.0) with
"1. Original Images/{a. Training Set,b. Testing Set}/IDRiD_XX.jpg" and
"2. All Segmentation Groundtruths/<set>/<k. Lesion>/IDRiD_XX_<MA|HE|EX|SE|OD>.tif".
The image goes through exactly the training preprocessing (FOV crop + resize,
disc-side heuristic v2, prior, train-split normalisation); the masks use the same
crop box with inclusive downsampling (src/interpretability/localization.py).

Provenance: every per-experiment CSV has a JSON sidecar (image size, masks id,
number of images, checkpoint size/mtime, git commit); a finished experiment is
skipped only when its sidecar matches the current masks and covers all images.
``--limit`` (smoke tests) is refused in the default output folder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

ROOT = _bootstrap.ROOT
DEFAULT_OUT = "results/localization_idrid"
SETS = {"a. Training Set": "train", "b. Testing Set": "test"}
LESIONS = {"MA": "1. Microaneurysms", "HE": "2. Haemorrhages", "EX": "3. Hard Exudates",
           "SE": "4. Soft Exudates", "OD": "5. Optic Disc"}
EXPECTED_FILES = {"images": 81, "MA": 81, "HE": 80, "EX": 81, "SE": 40, "OD": 81}  # IDRiD part A
LESION_UNION = ("MA", "HE", "EX", "SE")
ABLATION_COMPARATORS = ["A0", "A1", "A2", "A3", "A5", "A6"]
BASELINE_COMPARATORS = ["EfficientNetB3Plain", "AGCNNMedical", "MARRNetMedical", "CAMCLMedical", "DRFNetBaseline"]
PROPOSED = "A4"
SEEDS = (42, 43, 44)
SECONDARY = ["energy_lesions", "pointing_lesions", "iou10_lesions", "energy_OD"]
TOL_PX_AT_1024 = 15


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def _git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except OSError:
        return "unknown"


def _atomic_csv(df: pd.DataFrame, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)


def _atomic_json(obj, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_mask(path: Path):
    """Binary mask from an IDRiD .tif (single channel, or RGB/RGBA: the alpha channel
    is ignored; IDRiD_81_EX.tif is RGBA with an opaque alpha)."""
    import cv2
    if not path.exists():
        return None
    m = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise IOError(path)
    if m.ndim == 3:
        m = m[..., :3].max(axis=2)
    return m > 0


# ---------------------------------------------------------------------------- prepare
def prepare(idrid_root, out, image_size):
    from src.data.disc_side import HEURISTIC_VERSION, estimate_disc_side_v2
    from src.data.io import crop_and_resize, fov_bbox, read_rgb
    from src.evaluation.quality import fov_mask
    from src.interpretability.localization import downsample_mask, mask_centroid

    root, out = _abs(idrid_root).resolve(), _abs(out)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    h, w = image_size
    counts = {k: 0 for k in EXPECTED_FILES}
    rows = []
    for set_dir, split in SETS.items():
        for img_path in sorted((root / "1. Original Images" / set_dir).glob("IDRiD_*.jpg")):
            counts["images"] += 1
            iid = img_path.stem
            raw = read_rgb(img_path)
            bbox = fov_bbox(raw)                      # same box as RetinaDataset.load_image
            proc = crop_and_resize(raw, (h, w), fov_crop=True, bbox=bbox)
            fov = fov_mask(proc)
            masks = {"fov": fov}
            raw_area = {}
            for k, sub in LESIONS.items():
                m = read_mask(root / "2. All Segmentation Groundtruths" / set_dir / sub / f"{iid}_{k}.tif")
                if m is None:
                    masks[k] = np.zeros((h, w), bool)
                    continue
                counts[k] += 1
                if m.shape[:2] != raw.shape[:2]:
                    raise ValueError(f"{iid}_{k}: mask {m.shape} vs image {raw.shape}")
                raw_area[k] = float(m.mean())
                if not 0.0 < raw_area[k] < 0.5:
                    raise ValueError(f"{iid}_{k}: implausible mask area {raw_area[k]:.4f}")
                masks[k] = downsample_mask(m, bbox, (h, w))
            masks["lesions"] = np.logical_or.reduce([masks[k] for k in LESION_UNION])
            np.savez_compressed(out / "masks" / f"{iid}.npz", **masks)
            side, conf = estimate_disc_side_v2(raw)
            cx, cy = mask_centroid(masks["OD"])
            rec = {"image_id": iid, "rel_path": str(img_path.relative_to(root)).replace("\\", "/"),
                   "idrid_split": split, "grade": -1, "eye": "unknown", "patient_id": iid,
                   "source": "idrid", "disc_side": side, "disc_confidence": conf,
                   "disc_heuristic": HEURISTIC_VERSION, "od_cx": cx, "od_cy": cy,
                   "od_side": ("right" if cx >= w / 2.0 else "left") if cx == cx else None}
            for k in (*LESIONS, "lesions"):
                rec[f"area_{k}"] = float(masks[k][fov].mean())
            for k, v in raw_area.items():
                rec[f"raw_area_{k}"] = v
            rec["has_SE"] = bool(masks["SE"].any())
            rows.append(rec)
    if counts != EXPECTED_FILES:
        raise SystemExit(f"unexpected IDRiD file counts {counts} (expected {EXPECTED_FILES})")
    man = pd.DataFrame(rows)
    _atomic_csv(man, out / "manifest.csv")
    masks_id = hashlib.sha1((out / "manifest.csv").read_bytes()).hexdigest()[:12]
    _atomic_json({"image_size": [h, w], "n_images": len(man), "idrid_root": str(root), "masks_id": masks_id,
                  "file_counts": counts}, out / "meta.json")
    acc = (man["disc_side"] == man["od_side"]).mean()
    print(f"{len(man)} images -> {out}  | masks_id {masks_id} | disc heuristic vs OD mask: {acc:.3f} "
          f"| lesion area share (FOV): median {man['area_lesions'].median():.4f} max {man['area_lesions'].max():.4f}")


# ---------------------------------------------------------------------------- run
def _deepest_attention(maps, size_hw):
    import torch
    import torch.nn.functional as F
    if not maps:
        return None
    att = list(maps.values())[-1]
    if not torch.is_tensor(att) or att.dim() != 4:
        return None
    a = att.float().mean(dim=1, keepdim=True)
    a = F.interpolate(a, size=size_hw, mode="bilinear", align_corners=False)[0, 0]
    return a.detach().cpu().numpy()


def _metric_row(sal, masks, prior, tol_px):
    from src.interpretability.localization import localization_metrics, normalize_in, pearson_in
    fov = masks["fov"]
    v = np.asarray(sal)[fov]
    constant = bool(np.ptp(v) == 0) if v.size else True
    # a constant map (uniform reference, or an all-zero Grad-CAM) carries no location
    # information: scored as uniform (AUROC 0.5, energy ratio 1); flagged in the output
    sal = np.ones(fov.shape) if constant else normalize_in(sal, fov)
    rec = {"map_constant": constant}
    for k in ("lesions", "OD"):
        for name, val in localization_metrics(sal, masks[k], fov, tol_px=tol_px).items():
            rec[f"{name}_{k}"] = val
    for k in LESION_UNION:
        rec[f"auroc_{k}"] = localization_metrics(sal, masks[k], fov, tol_px=tol_px)["auroc"] if masks[k].any() else np.nan
    rec["corr_prior"] = pearson_in(sal, prior, fov)  # the prior this model was given
    return rec


def _config_seed(exp_name):
    m = re.match(r"^(.*)_s(\d+)$", exp_name)
    return (m.group(1), int(m.group(2))) if m else (exp_name, -1)


def _save_overlay(path, img, sal, lesion, fov):
    import cv2
    from src.data.io import write_png
    from src.interpretability.gradcam import overlay
    from src.interpretability.localization import normalize_in
    ov = np.ascontiguousarray(overlay(img, normalize_in(sal, fov).astype(np.float32)))
    cnt, _ = cv2.findContours(lesion.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cnt, -1, (255, 255, 255), 1)
    write_png(path, np.hstack([img, ov]))


def _sidecar_ok(csv_path: Path, expect: dict) -> bool:
    side = csv_path.with_suffix(".json")
    if not (csv_path.exists() and side.exists()):
        return False
    try:
        got = json.loads(side.read_text(encoding="utf-8"))
    except ValueError:
        return False
    return all(got.get(k) == v for k, v in expect.items())


def _run(exp_dirs, idrid_dir, idrid_root, out, save_maps=(), device=None, limit=None):
    import torch
    from _exp import load_experiment
    from gradcam import denorm
    from src.anatomical_maps import PriorBank, PriorParams
    from src.data.dataset import build_dataset
    from src.interpretability.gradcam import GradCAM

    if limit and _abs(out).resolve() == _abs(DEFAULT_OUT).resolve():
        raise SystemExit("--limit (smoke test) is not allowed in the default output folder; pass --out elsewhere")
    idrid_dir, out = _abs(idrid_dir), _abs(out)
    meta = json.loads((idrid_dir / "meta.json").read_text(encoding="utf-8"))
    root = _abs(idrid_root).resolve() if idrid_root else Path(meta["idrid_root"])
    man = pd.read_csv(idrid_dir / "manifest.csv", dtype={"image_id": str, "patient_id": str})
    if limit:
        man = man.head(int(limit))
    masks = {r: dict(np.load(idrid_dir / "masks" / f"{r}.npz")) for r in man["image_id"]}
    size = tuple(meta["image_size"])
    tol_px = int(round(TOL_PX_AT_1024 * size[1] / 1024))
    (out / "per_image").mkdir(parents=True, exist_ok=True)
    save_maps = {Path(s).name for s in (save_maps or [])}
    commit = _git_commit()
    base_meta = {"image_size": list(size), "masks_id": meta["masks_id"], "n_images": len(man), "tol_px": tol_px}

    ref_file = out / "per_image" / "reference.csv"
    if not _sidecar_ok(ref_file, base_meta):
        cfg0 = _bootstrap.compose()
        params = PriorParams.from_cfg(cfg0.get("prior"))
        anat = PriorBank("anatomical", *size, params=params)
        cent = PriorBank("centered_gaussian", *size, params=params)
        rows = []
        for r in man.itertuples(index=False):
            m = masks[r.image_id]
            prior = anat(r.disc_side)
            for name, sal in (("prior_anatomical", prior), ("prior_centered", cent(r.disc_side)),
                              ("uniform", np.ones(size, np.float32))):
                rows.append({"exp": "reference", "config": name, "seed": -1, "image_id": r.image_id,
                             "map": "reference", **_metric_row(sal, m, prior, tol_px)})
        _atomic_csv(pd.DataFrame(rows), ref_file)
        _atomic_json({**base_meta, "git_commit": commit}, ref_file.with_suffix(".json"))

    for e in exp_dirs:
        exp_name = Path(e).name
        ckpt = _abs(e) / "best.ckpt"
        st = ckpt.stat()
        expect = {**base_meta, "checkpoint_size": st.st_size, "checkpoint_mtime": int(st.st_mtime)}
        dst = out / "per_image" / f"{exp_name}.csv"
        if _sidecar_ok(dst, expect):
            print(f"[skip] {exp_name} (done, same masks/checkpoint)")
            continue
        exp, cfg, model, _, dev = load_experiment(e, device)
        if tuple(cfg.data.image_size) != size:
            raise SystemExit(f"{exp_name}: image_size {list(cfg.data.image_size)} != masks {list(size)}; "
                             "re-run prepare with --image-size")
        ds = build_dataset(cfg, "test", ROOT, train=False, df=man.copy(), data_root=root)
        config, seed = _config_seed(exp_name)
        cam_fn = GradCAM(model, model.gradcam_layer)
        rows = []
        try:
            for i in range(len(ds)):
                item = ds[i]
                row = ds.df.iloc[i]
                m = masks[row["image_id"]]
                x, p = item["image"][None].to(dev), item["prior"][None].to(dev)
                with torch.no_grad():
                    logits, maps = model(x, p)
                probs = torch.softmax(logits.float(), 1)[0].cpu().numpy()
                pred = int(probs.argmax())
                t_dr = 1 + int(probs[1:].argmax())
                prior_np = item["prior"][0].numpy()  # the prior this model receives (type from its config)
                base = {"exp": exp_name, "config": config, "seed": seed, "image_id": row["image_id"],
                        "pred": pred, "p_dr": float(1 - probs[0]),
                        **{f"prob_{k}": float(v) for k, v in enumerate(probs)}}
                cam_dr, _, _ = cam_fn(x, p, t_dr)
                rows.append({**base, "map": "gradcam_dr", "target": t_dr, **_metric_row(cam_dr, m, prior_np, tol_px)})
                cam_pred = cam_dr if pred == t_dr else cam_fn(x, p, pred)[0]
                rows.append({**base, "map": "gradcam_pred", "target": pred,
                             **_metric_row(cam_pred, m, prior_np, tol_px)})
                att = _deepest_attention(maps, size)
                if att is not None:
                    rows.append({**base, "map": "attention", "target": -1, **_metric_row(att, m, prior_np, tol_px)})
                if exp_name in save_maps:
                    d = out / "maps" / exp_name
                    img = denorm(item["image"], ds.mean, ds.std)
                    _save_overlay(d / f"{row['image_id']}_gradcam_dr.png", img, cam_dr, m["lesions"], m["fov"])
                    np.save(d / f"{row['image_id']}_gradcam_dr.npy", cam_dr.astype(np.float16))
                    if att is not None:
                        _save_overlay(d / f"{row['image_id']}_attention.png", img, att, m["lesions"], m["fov"])
        finally:
            cam_fn.remove()
        df = pd.DataFrame(rows)
        _atomic_csv(df, dst)
        _atomic_json({**expect, "git_commit": commit, "exp_dir": str(e)}, dst.with_suffix(".json"))
        g = df[df["map"] == "gradcam_dr"]
        print(f"{exp_name}: {len(g)} images | Grad-CAM(DR) lesion AUROC {g['auroc_lesions'].mean():.4f} "
              f"| energy {g['energy_lesions'].mean():.3f} | OD energy {g['energy_OD'].mean():.3f} "
              f"| constant maps {int(g['map_constant'].sum())}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------- analyze
def _boot_mean_ci(x, B=2000, seed=2026):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def _paired(a, b, B=2000, seed=2026):
    """Wilcoxon signed-rank (two-sided; zero differences dropped, 'wilcox') + bootstrap CI.
    Estimates are computed on the same complete pairs as the test."""
    from scipy.stats import wilcoxon
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    d = a - b
    res = {"n": int(len(d)), "estimate_a": float(a.mean()) if len(d) else np.nan,
           "estimate_b": float(b.mean()) if len(d) else np.nan}
    if len(d) < 5 or np.allclose(d, 0):
        return {**res, "mean_diff": float(d.mean()) if len(d) else np.nan, "ci_low": np.nan, "ci_high": np.nan,
                "p_value": np.nan if len(d) < 5 else 1.0}
    mean, lo, hi = _boot_mean_ci(d, B, seed)
    return {**res, "mean_diff": mean, "ci_low": lo, "ci_high": hi,
            "p_value": float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)}


def _check_design(df, idrid_dir, allow_incomplete):
    meta = json.loads((idrid_dir / "meta.json").read_text(encoding="utf-8"))
    n = meta["n_images"]
    problems = []
    for f in sorted(df["_file"].unique()):
        side = Path(f).with_suffix(".json")
        got = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
        if got.get("masks_id") != meta["masks_id"] or got.get("n_images") != n or got.get("image_size") != meta["image_size"]:
            problems.append(f"{Path(f).name}: provenance {dict((k, got.get(k)) for k in ('masks_id', 'n_images', 'image_size'))}"
                            f" != current masks {meta['masks_id']}/{n}/{meta['image_size']}")
    g = df[df["map"] == "gradcam_dr"]
    for c in [PROPOSED, *ABLATION_COMPARATORS, *BASELINE_COMPARATORS]:
        for s in SEEDS:
            k = g[(g["config"] == c) & (g["seed"] == s)]["image_id"].nunique()
            if k != n:
                problems.append(f"{c}_s{s}: {k}/{n} images")
    if problems:
        msg = "incomplete or inconsistent design:\n  " + "\n  ".join(problems)
        if not allow_incomplete:
            raise SystemExit(msg + "\n(use --allow-incomplete only for smoke tests)")
        print("WARNING " + msg)
    return not problems


def select_seeds(df):
    """The pre-specified analysis uses seeds 42-44 only; later seeds (D5) enter only the analysis with seed
    variance (scripts/localization_seed_bootstrap.py). Reference maps have seed -1."""
    return df[df["seed"].isin([*SEEDS, -1])].reset_index(drop=True)


def analyze(out, idrid_dir, n_boot=2000, allow_incomplete=False):
    from src.anatomical_maps import PriorParams, disc_center
    from src.evaluation.statistical_tests import holm_adjust, wilson_ci

    out, idrid_dir = _abs(out), _abs(idrid_dir)
    files = sorted((out / "per_image").glob("*.csv"))
    if not files:
        raise SystemExit(f"no per-image results in {out / 'per_image'}")
    df = pd.concat([pd.read_csv(f).assign(_file=str(f)) for f in files], ignore_index=True)
    df = select_seeds(df)
    complete = _check_design(df, idrid_dir, allow_incomplete)
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    metrics = ["auroc_lesions", "energy_lesions", "pointing_lesions", "iou10_lesions", "auroc_MA", "auroc_HE",
               "auroc_EX", "auroc_SE", "energy_OD", "corr_prior"]

    per_img = df.groupby(["config", "map", "image_id"], as_index=False)[metrics].mean()
    nseeds = df.groupby(["config", "map"])["seed"].nunique()
    nconst = df.groupby(["config", "map"])["map_constant"].sum()

    summ = []
    for (cfg, mp), g in per_img.groupby(["config", "map"]):
        rec = {"config": cfg, "map": mp, "n_images": g["image_id"].nunique(), "n_seeds": int(nseeds[(cfg, mp)]),
               "n_constant_maps": int(nconst[(cfg, mp)])}
        for mt in metrics:
            mean, lo, hi = _boot_mean_ci(g[mt], n_boot)
            rec[mt], rec[f"{mt}_lo"], rec[f"{mt}_hi"] = mean, lo, hi
        summ.append(rec)
    summ = pd.DataFrame(summ).sort_values(["map", "auroc_lesions"], ascending=[True, False])
    _atomic_csv(summ, tables / "localization_summary.csv")

    def scores(cfg, mp, mt):
        return per_img[(per_img["config"] == cfg) & (per_img["map"] == mp)].set_index("image_id")[mt]

    tests = []
    families = [("loc-ablation-primary", ABLATION_COMPARATORS, ["auroc_lesions"]),
                ("loc-baselines-primary", BASELINE_COMPARATORS, ["auroc_lesions"]),
                ("loc-secondary", ABLATION_COMPARATORS + BASELINE_COMPARATORS, SECONDARY)]
    for fam, comps, mts in families:
        for mt in mts:
            for c in comps:
                a, b = scores(PROPOSED, "gradcam_dr", mt), scores(c, "gradcam_dr", mt)
                if a.empty or b.empty:
                    continue
                a, b = a.align(b, join="inner")
                tests.append({"family": fam, "endpoint": mt, "map": "gradcam_dr", "group_a": PROPOSED, "group_b": c,
                              "test": "Wilcoxon signed-rank (two-sided), unit = image, seeds averaged",
                              **_paired(a.to_numpy(), b.to_numpy(), n_boot)})
    tests = pd.DataFrame(tests)
    if len(tests):
        tests["family_size"] = tests.groupby("family")["p_value"].transform(lambda p: int(p.notna().sum()))
        tests["p_adjusted"] = np.nan
        for fam, idx in tests.groupby("family").groups.items():
            tests.loc[idx, "p_adjusted"] = holm_adjust(tests.loc[idx, "p_value"].to_numpy())
        tests["significant_holm"] = tests["p_adjusted"] < 0.05
        if complete:
            sizes = tests.groupby("family")["family_size"].first().to_dict()
            assert sizes == {"loc-ablation-primary": 6, "loc-baselines-primary": 5, "loc-secondary": 44}, sizes
    _atomic_csv(tests, tables / "localization_tests.csv")

    # seed-level robustness of the primary comparison
    seed_rows = []
    g = df[df["map"] == "gradcam_dr"]
    for c in ABLATION_COMPARATORS + BASELINE_COMPARATORS:
        for s in sorted(set(g[g["config"] == PROPOSED]["seed"]) & set(g[g["config"] == c]["seed"])):
            a = g[(g["config"] == PROPOSED) & (g["seed"] == s)].set_index("image_id")["auroc_lesions"]
            b = g[(g["config"] == c) & (g["seed"] == s)].set_index("image_id")["auroc_lesions"]
            a, b = a.align(b, join="inner")
            seed_rows.append({"group_b": c, "seed": s, **_paired(a.to_numpy(), b.to_numpy(), n_boot)})
    seed_df = pd.DataFrame(seed_rows)
    if len(seed_df):
        _atomic_csv(seed_df, tables / "localization_by_seed.csv")
        pooled = tests[tests["family"] != "loc-secondary"].set_index("group_b")["mean_diff"] if len(tests) else {}
        sign = (seed_df.assign(pooled=seed_df["group_b"].map(pooled))
                .assign(same=lambda t: np.sign(t["mean_diff"]) == np.sign(t["pooled"]))
                .groupby("group_b").agg(n_seeds=("seed", "size"), seeds_same_sign=("same", "sum")).reset_index())
        _atomic_csv(sign, tables / "localization_seed_sign.csv")

    # optic disc: heuristic accuracy and prior disc position error
    man = pd.read_csv(idrid_dir / "manifest.csv")
    meta = json.loads((idrid_dir / "meta.json").read_text(encoding="utf-8"))
    h, w = meta["image_size"]
    ok = man["od_side"].notna()
    k, n = int((man.loc[ok, "disc_side"] == man.loc[ok, "od_side"]).sum()), int(ok.sum())
    lo, hi = wilson_ci(k, n)
    diag = float(np.hypot(h, w))
    params = PriorParams.from_cfg(_bootstrap.compose().get("prior"))

    def dist(side, cx, cy):
        px, py = disc_center(h, w, side, params)
        return float(np.hypot(px - cx, py - cy) / diag)
    man["prior_disc_err_heuristic"] = [dist(s, x, y) for s, x, y in zip(man["disc_side"], man["od_cx"], man["od_cy"])]
    man["prior_disc_err_true_side"] = [dist(s, x, y) if isinstance(s, str) else np.nan
                                       for s, x, y in zip(man["od_side"], man["od_cx"], man["od_cy"])]
    disc = {"heuristic_accuracy": k / n if n else np.nan, "k": k, "n": n, "wilson_low": lo, "wilson_high": hi,
            "prior_disc_err_heuristic_median": float(man["prior_disc_err_heuristic"].median()),
            "prior_disc_err_true_side_median": float(man["prior_disc_err_true_side"].median()),
            "prior_disc_err_true_side_iqr": [float(man["prior_disc_err_true_side"].quantile(q)) for q in (0.25, 0.75)],
            "od_cy_over_h_median": float((man["od_cy"] / h).median()),
            "od_cx_over_w_median_right": float((man.loc[man["od_side"] == "right", "od_cx"] / w).median()),
            "od_cx_over_w_median_left": float((man.loc[man["od_side"] == "left", "od_cx"] / w).median()),
            "lesion_area_share_median": float(man["area_lesions"].median()),
            "masks_id": meta["masks_id"], "design_complete": bool(complete)}
    _atomic_json(disc, tables / "localization_disc.json")

    prim = summ[summ["map"].isin(["gradcam_dr", "reference"])]
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"Model & Lesion AUROC & Energy ratio & Pointing game & OD energy ratio \\", r"\midrule"]
    for r in prim.itertuples(index=False):
        f = lambda m: f"{getattr(r, m):.3f} [{getattr(r, m + '_lo'):.3f}, {getattr(r, m + '_hi'):.3f}]"
        lines.append(f"{r.config} & {f('auroc_lesions')} & {f('energy_lesions')} & {f('pointing_lesions')} & "
                     f"{f('energy_OD')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (tables / "localization_summary.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    pd.set_option("display.width", 220)
    cols = ["config", "map", "n_seeds", "n_constant_maps", "auroc_lesions", "auroc_lesions_lo", "auroc_lesions_hi",
            "energy_lesions", "pointing_lesions", "energy_OD"]
    print(summ[cols].round(3).to_string(index=False))
    if len(tests):
        print(tests[["family", "endpoint", "group_b", "n", "estimate_a", "estimate_b", "mean_diff", "p_adjusted",
                     "significant_holm"]].round(4).to_string(index=False))
    print(json.dumps(disc, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--idrid-root", required=True)
    p.add_argument("--out", default="data/local/idrid")
    p.add_argument("--image-size", type=int, nargs=2, default=None, help="H W (default: data.image_size)")
    r = sub.add_parser("run")
    r.add_argument("--exp-dirs", nargs="+", required=True)
    r.add_argument("--idrid-dir", default="data/local/idrid")
    r.add_argument("--idrid-root", default=None, help="default: the absolute path recorded by prepare")
    r.add_argument("--out", default=DEFAULT_OUT)
    r.add_argument("--save-maps", nargs="*", default=[])
    r.add_argument("--device", default=None)
    r.add_argument("--limit", type=int, default=None, help="first N images only (smoke test, non-default --out)")
    a = sub.add_parser("analyze")
    a.add_argument("--out", default=DEFAULT_OUT)
    a.add_argument("--idrid-dir", default="data/local/idrid")
    a.add_argument("--n-boot", type=int, default=2000)
    a.add_argument("--allow-incomplete", action="store_true", help="smoke tests only")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        size = args.image_size or list(_bootstrap.compose()["data"]["image_size"])
        prepare(args.idrid_root, args.out, tuple(int(v) for v in size))
    elif args.cmd == "run":
        _run(args.exp_dirs, args.idrid_dir, args.idrid_root, args.out, args.save_maps, args.device, args.limit)
    else:
        analyze(args.out, args.idrid_dir, args.n_boot, args.allow_incomplete)


if __name__ == "__main__":
    sys.exit(main())
