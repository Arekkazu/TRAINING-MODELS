"""Model factory with one common interface.

``build_model(model_cfg, num_classes)`` takes the ``model`` section of the Hydra
config. Every model returns ``(logits, attention_maps: dict)`` from
``forward(x, prior=None)``.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch.nn as nn

from .architectures.agcnn_medical import AGCNNMedical
from .architectures.camcl_medical import CAMCLMedical
from .architectures.csanet_medical import (
    CSANetLarge,
    CSANetMedical,
    CSANetSmall,
    EfficientNetB3Plain,
)
from .architectures.drfnet_baseline import DRFNetBaseline
from .architectures.marrnet_medical import MARRNetMedical

MODEL_REGISTRY = {
    "CSANetMedical": CSANetMedical,          # EfficientNet-B3 + anatomical attention (proposed)
    "EfficientNetB3Plain": EfficientNetB3Plain,  # EfficientNet-B3, no attention
    "CSANetSmall": CSANetSmall,              # EfficientNet-B0 + attention
    "CSANetLarge": CSANetLarge,              # EfficientNet-B5 + attention
    "AGCNNMedical": AGCNNMedical,            # ResNet-50 + pyramid attention
    "MARRNetMedical": MARRNetMedical,        # EfficientNet-B2 + multi-stage attention
    "CAMCLMedical": CAMCLMedical,            # DenseNet-121 + attention
    "DRFNetBaseline": DRFNetBaseline,        # ResNet-34, no attention
}

_MODEL_KEYS = ("pretrained", "use_attention", "use_prior_injection", "attention_blocks",
               "alpha0", "gamma0", "dropout", "reduction", "hidden_dim")


def list_models() -> list[str]:
    return list(MODEL_REGISTRY)


def build_model(model_cfg: Mapping[str, Any], num_classes: int = 5) -> nn.Module:
    name = model_cfg["name"]
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {name!r}. Available: {list_models()}")
    kwargs = {k: model_cfg[k] for k in _MODEL_KEYS if k in model_cfg and model_cfg[k] is not None}
    if "attention_blocks" in kwargs:
        kwargs["attention_blocks"] = list(kwargs["attention_blocks"])
    return MODEL_REGISTRY[name](num_classes=num_classes, **kwargs)


def get_model(model_name: str, **kwargs) -> nn.Module:
    """Convenience wrapper: ``get_model("CSANetMedical", pretrained=False)``."""
    cfg = {"name": model_name, **kwargs}
    num_classes = cfg.pop("num_classes", 5)
    return build_model(cfg, num_classes)
