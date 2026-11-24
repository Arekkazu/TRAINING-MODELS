"""Training loss.

    L = CE_eps(logits, y; w) + lambda_att * (1/M) * sum_m (1 - Dice(Abar_m, P_m))

* CE with label smoothing eps (default 0.1); class weights w are ``None`` by
  default (the training set is physically balanced).
* Abar_m = channel mean of attention map m, P_m = prior resized (bilinear) to
  the resolution of map m. Soft Dice is computed per sample and averaged over
  the batch, in float32.
* The alignment term is added only when ``use_alignment_loss`` is True; with
  ``use_alignment_loss=False`` or ``lambda_att=0`` the loss is exactly CE.
  The alignment term is still reported (detached) for logging when maps exist.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-sample soft Dice between [B,1,h,w] maps in [0,1]. Returns [B]."""
    p = pred.float().flatten(1)
    t = target.float().flatten(1)
    inter = (p * t).sum(1)
    return (2.0 * inter + eps) / (p.sum(1) + t.sum(1) + eps)


def alignment_loss(attention_maps: Mapping[str, torch.Tensor], prior: torch.Tensor) -> torch.Tensor:
    """(1/M) sum_m mean_batch(1 - Dice(mean_c A_m, P_m))."""
    terms = []
    for att in attention_maps.values():
        a_bar = att.float().mean(dim=1, keepdim=True).clamp(0.0, 1.0)
        p = F.interpolate(prior.float(), size=att.shape[2:], mode="bilinear", align_corners=False)
        terms.append((1.0 - soft_dice(a_bar, p.clamp(0.0, 1.0))).mean())
    return torch.stack(terms).mean()


class TotalLoss(nn.Module):
    def __init__(self, label_smoothing: float = 0.1, class_weights: Sequence[float] | None = None,
                 use_alignment_loss: bool = True, lambda_att: float = 0.1):
        super().__init__()
        self.use_alignment_loss = bool(use_alignment_loss)
        self.lambda_att = float(lambda_att)
        w = torch.tensor(list(class_weights), dtype=torch.float32) if class_weights is not None else None
        self.register_buffer("class_weights", w, persistent=False)
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                attention_maps: Mapping[str, torch.Tensor] | None = None,
                prior: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        ce = F.cross_entropy(logits.float(), target, weight=self.class_weights,
                             label_smoothing=self.label_smoothing)
        has_maps = bool(attention_maps) and prior is not None
        if self.use_alignment_loss:
            if not has_maps:
                raise ValueError("use_alignment_loss=True requires attention maps and a prior")
            att = alignment_loss(attention_maps, prior)
            total = ce + self.lambda_att * att
        else:
            with torch.no_grad():
                att = alignment_loss(attention_maps, prior) if has_maps else torch.zeros((), device=ce.device)
            total = ce
        return {"total": total, "ce": ce, "att": att.detach()}


def build_loss(loss_cfg: Mapping) -> TotalLoss:
    return TotalLoss(
        label_smoothing=loss_cfg.get("label_smoothing", 0.1),
        class_weights=loss_cfg.get("class_weights", None),
        use_alignment_loss=loss_cfg.get("use_alignment_loss", True),
        lambda_att=loss_cfg.get("lambda_att", 0.1),
    )
