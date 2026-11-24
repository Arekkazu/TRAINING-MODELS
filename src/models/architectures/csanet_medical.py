"""EfficientNet + anatomical attention (CSANetMedical family) and the plain baseline.

The torchvision EfficientNet ``features`` container has only 9 children
(stem, 7 MBConv stages, 1x1 head conv). The original code iterated over those
9 children with attention indices [4, 9, 14], so only index 4 ever received
attention. Here the backbone is flattened into individual blocks
``[stem, MBConv_1, ..., MBConv_N, head]`` and ``attention_blocks`` index that
flat list. For EfficientNet-B3 (26 MBConv blocks):

    index 0 stem | 1-2 stage1 (24ch) | 3-5 stage2 (32ch) | 6-8 stage3 (48ch)
    9-13 stage4 (96ch) | 14-18 stage5 (136ch) | 19-24 stage6 (232ch)
    25-26 stage7 (384ch) | 27 head (1536ch)

so [4, 9, 14] places attention after one block at stride 4 (32 ch),
stride 16 (96 ch) and stride 16 (136 ch).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

from ..attention.anatomical_attention import AnatomicalAttentionModule
from .common import PriorAwareModel, classifier_head, infer_out_channels

_EFFNETS = {
    "b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights),
    "b3": (tvm.efficientnet_b3, tvm.EfficientNet_B3_Weights),
    "b5": (tvm.efficientnet_b5, tvm.EfficientNet_B5_Weights),
}


def flat_efficientnet_blocks(variant: str, pretrained: bool) -> list[nn.Module]:
    builder, weights = _EFFNETS[variant]
    net = builder(weights=weights.DEFAULT if pretrained else None)
    feats = net.features
    blocks = [feats[0]]
    for stage in feats[1:-1]:
        blocks.extend(list(stage))
    blocks.append(feats[-1])
    return blocks


class EfficientNetAttentionNet(PriorAwareModel):
    variant = "b3"
    default_blocks: tuple[int, ...] = (4, 9, 14)

    def __init__(self, num_classes: int = 5, pretrained: bool = True,
                 use_attention: bool = True, use_prior_injection: bool = True,
                 attention_blocks=None, alpha0: float = 0.5, gamma0: float = 0.8,
                 dropout: float = 0.4, reduction: int = 16, hidden_dim: int = 512,
                 **_ignored):
        super().__init__(use_attention, use_prior_injection)
        blocks = flat_efficientnet_blocks(self.variant, pretrained)
        self.blocks = nn.ModuleList(blocks)
        self.attention_blocks = [int(i) for i in (attention_blocks if attention_blocks is not None
                                                  else self.default_blocks)]
        chans = infer_out_channels(blocks)
        for i in self.attention_blocks:
            if not 0 <= i < len(blocks):
                raise ValueError(f"attention block {i} out of range [0, {len(blocks) - 1}]")
        self.attention_modules = nn.ModuleDict()
        if self.use_attention:
            for i in self.attention_blocks:
                self.attention_modules[str(i)] = AnatomicalAttentionModule(
                    chans[i], reduction=reduction, alpha0=alpha0, gamma0=gamma0,
                    use_prior_injection=self.use_prior_injection)
        self.num_features = chans[-1]
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = classifier_head(self.num_features, num_classes, dropout, hidden_dim)
        self.gradcam_layer = f"blocks.{len(blocks) - 1}"

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None):
        self._check_prior(prior)
        maps = {}
        for i, block in enumerate(self.blocks):
            x = block(x)
            key = str(i)
            if key in self.attention_modules:
                x, att = self.attention_modules[key](x, prior if self.use_prior_injection else None)
                maps[f"block{i}"] = att
        x = torch.flatten(self.avgpool(x), 1)
        return self.classifier(x), maps


class CSANetMedical(EfficientNetAttentionNet):
    """EfficientNet-B3 (ImageNet) + anatomical attention after flat blocks [4, 9, 14]."""
    variant = "b3"
    default_blocks = (4, 9, 14)


class EfficientNetB3Plain(EfficientNetAttentionNet):
    """EfficientNet-B3 with the same head and no attention (ablation A0 / baseline)."""
    variant = "b3"
    has_attention_modules = False

    def __init__(self, **kwargs):
        kwargs["use_attention"] = False
        kwargs["use_prior_injection"] = False
        super().__init__(**kwargs)


class CSANetSmall(EfficientNetAttentionNet):
    """EfficientNet-B0 variant; default blocks mirror B3's positions (stage2/4/5)."""
    variant = "b0"
    default_blocks = (3, 6, 9)


class CSANetLarge(EfficientNetAttentionNet):
    """EfficientNet-B5 variant; default blocks mirror B3's positions (stage2/4/5)."""
    variant = "b5"
    default_blocks = (5, 14, 21)
