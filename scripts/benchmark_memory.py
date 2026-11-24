#!/usr/bin/env python
"""Peak GPU memory and step time per model and physical batch size (no training).

    python scripts/benchmark_memory.py [--models ...] [--batch-sizes 1 2 4 8] [--steps 3]
                                       [--out results/benchmark] [hydra overrides]

For each model (its config group + the protocol's mechanism flags) and physical
batch size: one warm-up step and ``--steps`` timed training steps (AMP, the
training loss, AdamW, deterministic settings as in training) on random tensors
at data.image_size, plus timed forward passes (eval). Reports peak allocated /
reserved memory, s/step, and an epoch-time estimate for the train split
(2,478 images) and the validation split (531 images). File I/O and decoding
are excluded (use the image cache). Weights are random (pretrained=false):
memory and time do not depend on the weight values. Each (model, batch) runs in
its own subprocess so an out-of-memory error cannot poison the next one.
``fits_in_vram`` is False when the peak reserved memory exceeds the card: on
Windows the driver then spills to shared system memory (the run "works" but is
10-20x slower and its time is NOT representative); on Linux it would fail.
The epoch estimate assumes an optimizer step per micro-batch, so with gradient
accumulation it slightly overestimates the time for small physical batches.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
import torch

from src.models.factory import build_model
from src.training.engine import cpu_name, validate_cfg
from src.training.loss_functions import build_loss
from src.training.protocol import BASELINES, MODELS, PROPOSED, baseline_overrides
from src.utils.reproducibility import set_seed

N_TRAIN, N_VAL = 2478, 531


def bench(cfg, bs, steps, device):
    h, w = (int(v) for v in cfg.data.image_size)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg.model, cfg.data.num_classes).to(device).train()
    loss_fn = build_loss(cfg.loss).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    x = torch.randn(bs, 3, h, w, device=device)
    p = torch.rand(bs, 1, h, w, device=device)
    y = torch.randint(0, 5, (bs,), device=device)

    def step():
        with torch.autocast("cuda", dtype=torch.float16):
            logits, maps = model(x, p)
        loss = loss_fn(logits, y, maps, p)["total"]
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

    step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    t_step = (time.perf_counter() - t0) / steps
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        model(x, p)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            model(x, p)
        torch.cuda.synchronize()
    t_fwd = (time.perf_counter() - t0) / steps
    res = {"peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
           "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2),
           "s_per_step": round(t_step, 4), "s_per_val_batch": round(t_fwd, 4),
           "train_epoch_s": round(math.ceil(N_TRAIN / bs) * t_step, 1),
           "val_epoch_s": round(math.ceil(N_VAL / bs) * t_fwd, 1)}
    res["epoch_s"] = round(res["train_epoch_s"] + res["val_epoch_s"], 1)
    del model, opt, x, p, y
    torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=[PROPOSED, *BASELINES, "csanet_small", "csanet_large"],
                    choices=list(MODELS))
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out", default="results/benchmark")
    ap.add_argument("--single", nargs=2, default=None, metavar=("GROUP", "BATCH"), help=argparse.SUPPRESS)
    args, overrides = ap.parse_known_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the memory benchmark")
    if args.single:
        g, bs = args.single[0], int(args.single[1])
        flags = [] if g == PROPOSED else baseline_overrides(g, "same")
        cfg = validate_cfg(_bootstrap.compose([f"model={g}", *flags, "model.pretrained=false", *overrides]))
        set_seed(42, bool(cfg.train.deterministic))
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        base = {"model": cfg.model.name, "image_size": "x".join(map(str, cfg.data.image_size)),
                "batch_size": bs, "gpu": torch.cuda.get_device_name(0), "gpu_total_gib": round(total, 1),
                "cpu": cpu_name(), "torch": torch.__version__}
        try:
            r = base | bench(cfg, bs, args.steps, torch.device("cuda"))
            r["fits_in_vram"] = bool(r["peak_reserved_gib"] <= total)
        except (torch.OutOfMemoryError, RuntimeError) as e:  # AcceleratorError is a RuntimeError
            if "out of memory" not in str(e).lower():
                raise
            r = base | {"peak_alloc_gib": "OOM", "fits_in_vram": False}
        print("RESULT " + json.dumps(r), flush=True)
        return
    rows = []
    for g in args.models:
        for bs in args.batch_sizes:
            cmd = [sys.executable, __file__, "--single", g, str(bs), "--steps", str(args.steps), *overrides]
            out = subprocess.run(cmd, capture_output=True, text=True)
            res = [json.loads(line[7:]) for line in out.stdout.splitlines() if line.startswith("RESULT ")]
            r = res[0] if res else {"model": MODELS[g], "batch_size": bs, "peak_alloc_gib": "error",
                                    "fits_in_vram": False, "error": out.stderr[-300:]}
            print(r, flush=True)
            rows.append(r)
            if not r.get("fits_in_vram", False):
                break  # larger batches will not fit either
    out = Path(args.out)
    out = out if out.is_absolute() else _bootstrap.ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    tag = next((r["image_size"] for r in rows if "image_size" in r), "none")
    pd.DataFrame(rows).to_csv(out / f"memory_{tag}.csv", index=False, lineterminator="\n")
    print(f"-> {out / f'memory_{tag}.csv'}")


if __name__ == "__main__":
    main()
