"""Anatomical attention module (Eq. 4 of the revised manuscript).

    A_s  = mean_c sigmoid(BN(DWConv3x3(ReLU(BN(Conv1x1(F))))))      in [0,1]^{1xHxW}
    A_c  = sigmoid(FC(ReLU(FC(GAP(F)))))                             in [0,1]^{Cx1x1}
    M    = alpha * A_s + (1 - alpha) * A_c                          (broadcast to CxHxW)
    A    = gamma * (M ⊙ P) + (1 - gamma) * 1   if use_prior_injection
    A    = M                                   otherwise
    F_out = F + Conv1x1(F ⊙ A)

Channel widths: the channel branch uses C/r hidden units (r = reduction = 16,
at least 1); the spatial branch uses max(8, C/r) channels (capped at C), so the
first attention point of CSANetMedical (32 channels) gets 8 instead of 2.

alpha and gamma are learnable scalars initialised to alpha0 / gamma0 and clipped
to [0, 1] in the forward pass so that A stays a convex combination.
P is resized (bilinear) to the feature resolution.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AnatomicalAttentionModule(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16, alpha0: float = 0.5,
                 gamma0: float = 0.8, use_prior_injection: bool = True,
                 min_spatial_channels: int = 8):
        super().__init__()
        self.use_prior_injection = bool(use_prior_injection)
        self.alpha = nn.Parameter(torch.tensor(float(alpha0)))
        self.gamma = nn.Parameter(torch.tensor(float(gamma0)))
        red = max(1, in_channels // reduction)
        red_s = min(in_channels, max(int(min_spatial_channels), in_channels // reduction))

        # spatial branch
        self.sa = nn.Sequential(
            nn.Conv2d(in_channels, red_s, 1, bias=True),
            nn.BatchNorm2d(red_s),
            nn.ReLU(inplace=False),
            nn.Conv2d(red_s, red_s, 3, padding=1, groups=red_s, bias=True),
            nn.BatchNorm2d(red_s),
            nn.Sigmoid(),
        )
        # channel branch
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(in_channels, red, bias=True),
            nn.ReLU(inplace=False),
            nn.Linear(red, in_channels, bias=True),
            nn.Sigmoid(),
        )
        self.residual_conv = nn.Conv2d(in_channels, in_channels, 1, bias=False)

    def forward(self, features: torch.Tensor, prior: torch.Tensor | None = None):
        b, c, h, w = features.shape
        a_s = self.sa(features).mean(dim=1, keepdim=True)          # [B,1,H,W]
        a_c = self.ca(features).view(b, c, 1, 1)                   # [B,C,1,1]
        alpha = self.alpha.clamp(0.0, 1.0)
        m = alpha * a_s + (1.0 - alpha) * a_c                      # [B,C,H,W]
        if self.use_prior_injection:
            if prior is None:
                raise ValueError("use_prior_injection=True but no prior was given")
            p = F.interpolate(prior.to(m.dtype), size=(h, w), mode="bilinear",
                              align_corners=False)
            gamma = self.gamma.clamp(0.0, 1.0)
            att = gamma * (m * p) + (1.0 - gamma)
        else:
            att = m
        out = features + self.residual_conv(features * att)
        return out, att
