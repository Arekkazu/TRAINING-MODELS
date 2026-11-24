"""MARRNetMedical: EfficientNet-B2 with attention after stages 2, 4 and 5.

Here indices refer to the 9 children of torchvision's ``features``
(stage outputs: 2 -> 24 ch, 4 -> 88 ch, 5 -> 120 ch); channels are inferred.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B2_Weights, efficientnet_b2

from ..attention.anatomical_attention import AnatomicalAttentionModule
from .common import PriorAwareModel, classifier_head, infer_out_channels


class MARRNetMedical(PriorAwareModel):
    default_stages = (2, 4, 5)

    def __init__(self, num_classes: int = 5, pretrained: bool = True,
                 use_attention: bool = True, use_prior_injection: bool = True,
                 attention_blocks=None, alpha0: float = 0.5, gamma0: float = 0.8,
                 dropout: float = 0.4, reduction: int = 16, hidden_dim: int = 512,
                 **_ignored):
        super().__init__(use_attention, use_prior_injection)
        net = efficientnet_b2(weights=EfficientNet_B2_Weights.DEFAULT if pretrained else None)
        self.features = net.features
        self.attention_stages = [int(i) for i in (attention_blocks or self.default_stages)]
        chans = infer_out_channels(list(self.features))
        self.attention_modules = nn.ModuleDict()
        if self.use_attention:
            for i in self.attention_stages:
                self.attention_modules[str(i)] = AnatomicalAttentionModule(
                    chans[i], reduction, alpha0, gamma0, self.use_prior_injection)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = classifier_head(chans[-1], num_classes, dropout, hidden_dim)
        self.gradcam_layer = f"features.{len(self.features) - 1}"

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None):
        self._check_prior(prior)
        maps = {}
        for i, block in enumerate(self.features):
            x = block(x)
            if str(i) in self.attention_modules:
                x, att = self.attention_modules[str(i)](x, prior if self.use_prior_injection else None)
                maps[f"stage{i}"] = att
        z = torch.flatten(self.avgpool(x), 1)
        return self.classifier(z), maps
