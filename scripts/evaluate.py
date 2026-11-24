#!/usr/bin/env python
"""Generate predictions_{val,test}.csv from a trained experiment.

    python scripts/evaluate.py --exp-dir results/CSANetMedical_s42 [--splits val test]
                               [--checkpoint path/to/best.ckpt]

Uses the experiment's own config_resolved.yaml (same image size, prior, model).
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
from omegaconf import OmegaConf

from src.training.engine import (ROOT, build_everything, evaluate_splits, load_checkpoint,
                                 resolve_device, setup_logging)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--splits", nargs="+", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    exp = Path(args.exp_dir)
    exp = exp if exp.is_absolute() else ROOT / exp
    cfg = OmegaConf.load(exp / "config_resolved.yaml")
    cfg.model.pretrained = False  # weights come from the checkpoint
    if args.device:
        cfg.train.device = args.device
    setup_logging(exp)
    device = resolve_device(cfg.train.device)
    model, loss_fn = build_everything(cfg, device)
    load_checkpoint(model, Path(args.checkpoint) if args.checkpoint else exp / "best.ckpt", device)
    evaluate_splits(cfg, model, loss_fn, device, exp, args.splits)


if __name__ == "__main__":
    main()
