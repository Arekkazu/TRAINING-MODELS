#!/usr/bin/env python
"""Pre-load (or check) the ImageNet weights of every backbone in $TORCH_HOME.

    python scripts/fetch_weights.py            # download missing weights (needs internet)
    python scripts/fetch_weights.py --check    # only report; exit 1 if any is missing

Backbones: EfficientNet-B0/B2/B3/B5, ResNet-34/50, DenseNet-121 (torchvision
DEFAULT = ImageNet-1k weights). Files go to ``$TORCH_HOME/hub/checkpoints``
(default ``~/.cache/torch/hub/checkpoints``). For a lab PC without internet,
run this on a connected machine and copy that folder to the same location on
the lab PC (or point TORCH_HOME at the copied folder's parent ``hub``'s parent),
e.g.  rsync -av ~/.cache/torch/hub/checkpoints/ lab:~/.cache/torch/hub/checkpoints/
"""
import argparse
import sys

import _bootstrap  # noqa: F401

from src.models.weights import BACKBONES, build_backbone, checkpoint_dir, weights_file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="do not download; exit 1 if any file is missing")
    ap.add_argument("--only", nargs="*", default=None, choices=list(BACKBONES))
    a = ap.parse_args()
    print(f"checkpoint dir: {checkpoint_dir()}")
    missing = []
    for name in a.only or BACKBONES:
        f = weights_file(name)
        if f.exists():
            print(f"[ok]      {name:16s} {f.name} ({f.stat().st_size / 2**20:.1f} MB)")
            continue
        if a.check:
            print(f"[missing] {name:16s} {f.name}")
            missing.append(name)
            continue
        print(f"[fetch]   {name:16s} {f.name}", flush=True)
        try:
            build_backbone(name, pretrained=True)
        except RuntimeError as e:
            print(f"[error]   {name}: {e}")
            missing.append(name)
    if missing:
        print(f"missing weights: {missing}")
        sys.exit(1)
    print("all backbone weights available")


if __name__ == "__main__":
    main()
