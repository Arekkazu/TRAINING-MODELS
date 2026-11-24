"""CAMCLMedical: DenseNet-121 with anatomical attention on the final feature map.

The original class also returned a contrastive projection and CAM logits, but
no contrastive loss was ever implemented in the training code. Under the common
protocol (cross-entropy [+ alignment loss]) those heads are dead parameters, so
they were removed; the model follows the common interface.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import DenseNet121_Weights, densenet121

from ..attention.anatomical_attention import AnatomicalAttentionModule
from .common import PriorAwareModel, classifier_head


class CAMCLMedical(PriorAwareModel):
    def __init__(self, num_classes: int = 5, pretrained: bool = True,
                 use_attention: bool = True, use_prior_injection: bool = True,
                 alpha0: float = 0.5, gamma0: float = 0.8, dropout: float = 0.4,
                 reduction: int = 16, hidden_dim: int = 512, **_ignored):
        super().__init__(use_attention, use_prior_injection)
        net = densenet121(weights=DenseNet121_Weights.DEFAULT if pretrained else None)
        self.features = net.features  # ends with norm5 (no ReLU)
        self.attention_modules = nn.ModuleDict()
        if self.use_attention:
            self.attention_modules["final"] = AnatomicalAttentionModule(
                1024, reduction, alpha0, gamma0, self.use_prior_injection)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = classifier_head(1024, num_classes, dropout, hidden_dim)
        self.gradcam_layer = "features.norm5"

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None):
        self._check_prior(prior)
        x = F.relu(self.features(x))
        maps = {}
        if self.use_attention:
            x, att = self.attention_modules["final"](x, prior if self.use_prior_injection else None)
            maps["final"] = att
        z = torch.flatten(self.avgpool(x), 1)
        return self.classifier(z), maps
