"""Shared pieces for all architectures.

Every model implements ``forward(x, prior=None) -> (logits, attention_maps)``
where ``attention_maps`` is a dict ``{name: A}`` with ``A`` of shape [B,C,h,w]
(empty for models without attention). ``prior`` is [B,1,H,W] in [0,1]; it is
only *used* by the forward pass when ``use_attention and use_prior_injection``.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def classifier_head(in_features: int, num_classes: int, dropout: float,
                    hidden: int = 512) -> nn.Sequential:
    """Linear(in, hidden) - ReLU - Dropout(p) - Linear(hidden, num_classes)."""
    return nn.Sequential(
        nn.Linear(in_features, hidden),
        nn.ReLU(inplace=True),
        nn.Dropout(float(dropout)),
        nn.Linear(hidden, num_classes),
    )


@torch.no_grad()
def infer_out_channels(blocks, size: int = 64) -> list[int]:
    """Output channels of each block in a sequential list (dummy forward)."""
    was_training = [b.training for b in blocks]
    for b in blocks:
        b.eval()
    x = torch.zeros(1, 3, size, size)
    chans = []
    for b in blocks:
        x = b(x)
        chans.append(int(x.shape[1]))
    for b, t in zip(blocks, was_training):
        b.train(t)
    return chans


class PriorAwareModel(nn.Module):
    """Base class: stores the mechanism flags and validates the prior."""

    has_attention_modules = True
    gradcam_layer: str = ""

    def __init__(self, use_attention: bool = True, use_prior_injection: bool = True):
        super().__init__()
        self.use_attention = bool(use_attention)
        self.use_prior_injection = bool(use_prior_injection) and self.use_attention

    def _check_prior(self, prior):
        if self.use_prior_injection and prior is None:
            raise ValueError(f"{type(self).__name__}: use_prior_injection=True requires a prior")
