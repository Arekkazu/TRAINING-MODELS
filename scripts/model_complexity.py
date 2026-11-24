#!/usr/bin/env python
"""Parameters and FLOPs of every architecture, measured at data.image_size.

    python scripts/model_complexity.py [--models csanet_medical agcnn_medical ...]
                                       [--out results/complexity] [hydra overrides]

FLOPs are counted with torch.utils.flop_counter.FlopCounterMode on one
[1, 3, H, W] input (1 multiply-add = 2 FLOPs; convolutions, matmuls and
linear layers; element-wise ops are not counted). GMACs = GFLOPs / 2.
Each model is built from its config group with its own flags; the prior is
passed when the model uses prior injection.
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from src.models.factory import build_model

GROUPS = ["csanet_medical", "efficientnet_b3_plain", "agcnn_medical", "marrnet_medical",
          "camcl_medical", "drfnet_baseline", "csanet_small", "csanet_large"]


def measure(model, h, w) -> dict:
    model.eval()
    x = torch.zeros(1, 3, h, w)
    p = torch.zeros(1, 1, h, w)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x, p)
    flops = fc.get_total_flops()
    n = sum(q.numel() for q in model.parameters())
    nt = sum(q.numel() for q in model.parameters() if q.requires_grad)
    return {"params": n, "params_M": round(n / 1e6, 3), "trainable_params": nt,
            "gflops": round(flops / 1e9, 3), "gmacs": round(flops / 2e9, 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=GROUPS)
    ap.add_argument("--out", default="results/complexity")
    args, overrides = ap.parse_known_args()
    rows = []
    for g in args.models:
        cfg = _bootstrap.compose([f"model={g}", *overrides])
        cfg.model.pretrained = False  # architecture only; no weight download needed
        h, w = (int(v) for v in cfg.data.image_size)
        model = build_model(cfg.model, cfg.data.num_classes)
        r = {"model": cfg.model.name, "config_group": g, "image_size": f"{h}x{w}",
             "use_attention": bool(cfg.model.use_attention),
             "use_prior_injection": bool(cfg.model.use_prior_injection), **measure(model, h, w)}
        rows.append(r)
        print(r)
    out = Path(args.out)
    out = out if out.is_absolute() else _bootstrap.ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "model_complexity.csv", index=False, lineterminator="\n")
    (out / "model_complexity.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"-> {out / 'model_complexity.csv'}")


if __name__ == "__main__":
    main()
