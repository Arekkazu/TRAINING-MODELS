#!/usr/bin/env python
"""Grad-CAM maps for a trained experiment.

    python scripts/gradcam.py --exp-dir results/A4_s42 [--split test] [--n 20 | --ids id1 id2]
        [--target-layer blocks.27] [--class pred|true|<int>]
        [--ref-masks DIR --top-percent 10]

Outputs in <exp>/gradcam/<split>/: <image_id>.png (image | overlay), <image_id>.npy
(CAM at data.image_size), <image_id>.json (label, pred, probs, layer) and
gradcam_summary.csv. With --ref-masks, each reference mask DIR/<image_id>.png
(any non-zero pixel = ROI, original image geometry) is cropped/resized with the
same FOV transform as the image and IoU(top-k% CAM, mask) is reported.
"""
import argparse
import json

import _bootstrap  # noqa: F401
import cv2
import numpy as np
import pandas as pd

from _exp import exp_path, load_experiment
from src.data.dataset import build_dataset
from src.data.io import crop_and_resize, fov_bbox, read_rgb, write_png
from src.interpretability.gradcam import GradCAM, iou, overlay, topk_mask


def denorm(img_chw, mean, std) -> np.ndarray:
    x = img_chw.numpy().transpose(1, 2, 0) * np.asarray(std) + np.asarray(mean)
    return (x.clip(0, 1) * 255).astype(np.uint8)


def load_ref_mask(ref_dir, row, ds):
    path = ref_dir / f"{row['image_id']}.png"
    if not path.exists():
        return None
    raw = read_rgb(ds.data_root / row["rel_path"])
    m = read_rgb(path)
    if m.shape[:2] != raw.shape[:2]:
        m = cv2.resize(m, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_NEAREST)
    m = crop_and_resize(m, ds.size, fov_crop=ds.fov_crop, bbox=fov_bbox(raw) if ds.fov_crop else None,
                        interpolation=cv2.INTER_NEAREST)
    return m.max(axis=2) > 0


def explain(model, ds, dev, idx, layer, out, cls="pred", ref_dir=None, top_percent=10.0):
    cam_fn = GradCAM(model, layer)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        for i in idx:
            item = ds[int(i)]
            row = ds.df.iloc[int(i)]
            x = item["image"][None].to(dev)
            p = item["prior"][None].to(dev)
            target = None if cls == "pred" else (int(row["grade"]) if cls == "true" else int(cls))
            cam, probs, c = cam_fn(x, p, target)
            img = denorm(item["image"], ds.mean, ds.std)
            iid = row["image_id"]
            write_png(out / f"{iid}.png", np.hstack([img, overlay(img, cam)]))  # unicode-safe
            np.save(out / f"{iid}.npy", cam)
            rec = {"image_id": iid, "grade": int(row["grade"]), "pred": int(np.argmax(probs)),
                   "cam_class": c, "probs": [round(float(v), 6) for v in probs],
                   "target_layer": layer, "image_size": list(ds.size), "disc_side": row["disc_side"]}
            if ref_dir is not None:
                m = load_ref_mask(ref_dir, row, ds)
                rec["iou_topk"] = iou(topk_mask(cam, top_percent), m) if m is not None else None
                rec["top_percent"] = top_percent
            (out / f"{iid}.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
            rows.append({k: v for k, v in rec.items() if k != "probs"})
    finally:
        cam_fn.remove()
    return pd.DataFrame(rows)


def run(exp_dir, split="test", n=20, ids=None, target_layer=None, cls="pred", ref_masks=None,
        top_percent=10.0, device=None):
    exp, cfg, model, _, dev = load_experiment(exp_dir, device)
    ds = build_dataset(cfg, split, _bootstrap.ROOT, train=False)
    if ids:
        idx = list(ds.df.index[ds.df["image_id"].isin(ids)])
    else:
        idx = list(np.linspace(0, len(ds) - 1, num=min(n, len(ds)), dtype=int))
    out = exp / "gradcam" / split
    summ = explain(model, ds, dev, idx, target_layer or model.gradcam_layer, out, cls,
                   exp_path(ref_masks) if ref_masks else None, top_percent)
    summ.to_csv(out / "gradcam_summary.csv", index=False, lineterminator="\n")
    print(f"{len(summ)} Grad-CAM maps -> {out}")
    if ref_masks and "iou_topk" in summ and summ["iou_topk"].notna().any():
        print(f"IoU(top-{top_percent}% CAM, reference): mean {summ['iou_topk'].mean():.4f} "
              f"over {summ['iou_topk'].notna().sum()} images")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--target-layer", default=None)
    ap.add_argument("--class", dest="cls", default="pred")
    ap.add_argument("--ref-masks", default=None)
    ap.add_argument("--top-percent", type=float, default=10.0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    run(a.exp_dir, a.split, a.n, a.ids, a.target_layer, a.cls, a.ref_masks, a.top_percent, a.device)


if __name__ == "__main__":
    main()
