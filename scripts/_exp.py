"""Load a trained experiment (config_resolved.yaml + best.ckpt)."""
from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

from src.training.engine import ROOT, build_everything, load_checkpoint, resolve_device


def exp_path(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def load_experiment(exp_dir, device: str | None = None, checkpoint: str | None = None):
    exp = exp_path(exp_dir)
    cfg = OmegaConf.load(exp / "config_resolved.yaml")
    cfg.model.pretrained = False  # weights come from the checkpoint
    if device:
        cfg.train.device = device
    dev = resolve_device(cfg.train.device)
    model, loss_fn = build_everything(cfg, dev)
    load_checkpoint(model, exp_path(checkpoint) if checkpoint else exp / "best.ckpt", dev)
    model.eval()
    return exp, cfg, model, loss_fn, dev
