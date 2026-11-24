"""DRFNetBaseline: plain ResNet-34 classifier (no attention, prior ignored)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet34_Weights, resnet34

from .common import PriorAwareModel, classifier_head


class DRFNetBaseline(PriorAwareModel):
    has_attention_modules = False

    def __init__(self, num_classes: int = 5, pretrained: bool = True, dropout: float = 0.4,
                 hidden_dim: int = 256, **_ignored):
        super().__init__(use_attention=False, use_prior_injection=False)
        net = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.features = nn.Sequential(*list(net.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = classifier_head(512, num_classes, dropout, hidden_dim)
        self.gradcam_layer = "features.7"

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None):
        z = torch.flatten(self.avgpool(self.features(x)), 1)
        return self.classifier(z), {}
