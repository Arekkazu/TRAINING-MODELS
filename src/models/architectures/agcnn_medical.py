"""AGCNNMedical: ResNet-50 with attention on a feature pyramid (layer1-3).

Attended pyramid features are upsampled/downsampled to layer3 resolution,
concatenated, fused by a 1x1 conv and then resized to layer4 resolution and
added to layer4 (residual). The original code compared shapes that never
matched (layer3 is 2x layer4), silently discarding layer4.
With ``use_attention=False`` the model is a plain ResNet-50 classifier.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet50_Weights, resnet50

from ..attention.anatomical_attention import AnatomicalAttentionModule
from .common import PriorAwareModel, classifier_head


class AGCNNMedical(PriorAwareModel):
    def __init__(self, num_classes: int = 5, pretrained: bool = True,
                 use_attention: bool = True, use_prior_injection: bool = True,
                 alpha0: float = 0.5, gamma0: float = 0.8, dropout: float = 0.4,
                 reduction: int = 16, hidden_dim: int = 512, **_ignored):
        super().__init__(use_attention, use_prior_injection)
        net = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3, self.layer4 = net.layer1, net.layer2, net.layer3, net.layer4
        self.pyramid = {"layer1": 256, "layer2": 512, "layer3": 1024}
        self.attention_modules = nn.ModuleDict()
        if self.use_attention:
            for name, ch in self.pyramid.items():
                self.attention_modules[name] = AnatomicalAttentionModule(
                    ch, reduction, alpha0, gamma0, self.use_prior_injection)
            self.fusion = nn.Sequential(
                nn.Conv2d(sum(self.pyramid.values()), 2048, 1, bias=False),
                nn.BatchNorm2d(2048), nn.ReLU(inplace=True))
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = classifier_head(2048, num_classes, dropout, hidden_dim)
        self.gradcam_layer = "layer4"

    def forward(self, x: torch.Tensor, prior: torch.Tensor | None = None):
        self._check_prior(prior)
        x = self.stem(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        maps = {}
        if self.use_attention:
            p = prior if self.use_prior_injection else None
            outs = []
            for name, feat in (("layer1", x1), ("layer2", x2), ("layer3", x3)):
                f_att, att = self.attention_modules[name](feat, p)
                maps[name] = att
                if name != "layer3":
                    f_att = F.interpolate(f_att, size=x3.shape[2:], mode="bilinear", align_corners=False)
                outs.append(f_att)
            fused = self.fusion(torch.cat(outs, dim=1))
            fused = F.adaptive_avg_pool2d(fused, x4.shape[2:])
            x4 = x4 + fused
        z = torch.flatten(self.avgpool(x4), 1)
        return self.classifier(z), maps
