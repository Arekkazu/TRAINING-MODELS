#!/usr/bin/env python
"""Generate predictions from a trained experiment.

    python scripts/evaluate.py --exp-dir results/A4_s42 [--splits val test]
                               [--checkpoint path/to/best.ckpt]
    python scripts/evaluate.py --exp-dir results/A4_s42 --external auto
                               [--external-root /data/aptos2019/train_images] [--external-name external]

Uses the experiment's own config_resolved.yaml (same image size, prior settings,
model and train-split normalisation). ``--external`` writes
``predictions_<external-name>.csv`` (default ``predictions_external.csv``) with
the same schema and ``split=external``. ``--external auto`` picks the external
manifest that matches the experiment's training data (dataset_name eyepacs ->
data/external_aptos_main.csv, fused -> data/external_aptos_fused.csv). The image
root defaults to the ``images_root`` of the manifest's JSON sidecar (relative to
the repository) and can be overridden with --external-root.
Without --external, predictions_{val,test}.csv are (re)written.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from omegaconf import OmegaConf

from src.training.engine import (ROOT, build_everything, evaluate_external, evaluate_splits,
                                 load_checkpoint, resolve_device, setup_logging)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--external", default=None, help="external manifest CSV")
    ap.add_argument("--external-root", default=None, help="folder that rel_path is relative to")
    ap.add_argument("--external-name", default="external")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    exp = _abs(args.exp_dir)
    cfg = OmegaConf.load(exp / "config_resolved.yaml")
    cfg.model.pretrained = False  # weights come from the checkpoint
    if args.device:
        cfg.train.device = args.device
    setup_logging(exp)
    device = resolve_device(cfg.train.device)
    model, loss_fn = build_everything(cfg, device)
    load_checkpoint(model, _abs(args.checkpoint) if args.checkpoint else exp / "best.ckpt", device)
    if args.external:
        if args.external == "auto":
            variant = "fused" if cfg.get("dataset_name", "eyepacs") == "fused" else "main"
            local = f"data/local/external_aptos_{variant}.csv"  # built on this machine (not versioned)
            args.external = local if _abs(local).exists() else f"data/external_aptos_{variant}.csv"
        manifest = _abs(args.external)
        root = args.external_root
        if root is None:
            side = manifest.with_suffix(".json")
            if not side.exists():
                raise SystemExit("--external-root is required (no manifest JSON sidecar)")
            root = json.loads(side.read_text(encoding="utf-8"))["images_root"]
        evaluate_external(cfg, model, loss_fn, device, exp, manifest, _abs(root), args.external_name)
    else:
        evaluate_splits(cfg, model, loss_fn, device, exp, args.splits)


if __name__ == "__main__":
    main()
