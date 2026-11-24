"""ImageNet weights of the torchvision backbones (offline-friendly).

torchvision caches weights in ``$TORCH_HOME/hub/checkpoints`` (default
``~/.cache/torch/hub/checkpoints``). On a machine without internet the cache
must be filled beforehand with ``python scripts/fetch_weights.py`` (on a
connected machine) and copied over; ``build_backbone`` raises a clear error
instead of a raw URLError when the file is missing and cannot be downloaded.
"""

from __future__ import annotations

import urllib.error
from pathlib import Path
from urllib.parse import urlparse

import torch
from torchvision import models as tvm

BACKBONES = {  # name -> (builder, weights enum); every backbone used by the factory
    "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights),
    "efficientnet_b2": (tvm.efficientnet_b2, tvm.EfficientNet_B2_Weights),
    "efficientnet_b3": (tvm.efficientnet_b3, tvm.EfficientNet_B3_Weights),
    "efficientnet_b5": (tvm.efficientnet_b5, tvm.EfficientNet_B5_Weights),
    "resnet34": (tvm.resnet34, tvm.ResNet34_Weights),
    "resnet50": (tvm.resnet50, tvm.ResNet50_Weights),
    "densenet121": (tvm.densenet121, tvm.DenseNet121_Weights),
}


def checkpoint_dir() -> Path:
    return Path(torch.hub.get_dir()) / "checkpoints"


def weights_file(name: str) -> Path:
    _, enum = BACKBONES[name]
    return checkpoint_dir() / Path(urlparse(enum.DEFAULT.url).path).name


def build_backbone(name: str, pretrained: bool):
    builder, enum = BACKBONES[name]
    if not pretrained:
        return builder(weights=None)
    try:
        return builder(weights=enum.DEFAULT)
    except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
        raise RuntimeError(
            f"ImageNet weights for {name} are not in {checkpoint_dir()} and could not be downloaded "
            f"({type(e).__name__}: {e}). Run 'python scripts/fetch_weights.py' on a machine with "
            f"internet and copy {checkpoint_dir()} (or set TORCH_HOME), or use model.pretrained=false "
            f"for smoke tests only.") from e
