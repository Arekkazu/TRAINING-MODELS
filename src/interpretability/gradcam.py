"""Grad-CAM with forward/backward hooks (no external dependency).

cam = ReLU(sum_k w_k * A_k),  w_k = mean_{h,w} d y_c / d A_k
computed at ``target_layer`` (module name, e.g. "blocks.27"), upsampled
(bilinear) to the input size and min-max normalised to [0, 1].
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: str):
        self.model = model
        self.layer = model.get_submodule(target_layer)
        self._act = None
        self._grad = None
        self._h1 = self.layer.register_forward_hook(self._fwd)

    def _fwd(self, module, inp, out):
        self._act = out
        if out.requires_grad:  # plain no-grad forwards pass through the hooked model
            out.register_hook(self._save_grad)

    def _save_grad(self, g):
        self._grad = g

    def remove(self):
        self._h1.remove()

    def __call__(self, x: torch.Tensor, prior: torch.Tensor | None = None, target: int | None = None):
        """x: [1,3,H,W]. Returns (cam [H,W] numpy in [0,1], probs [C], target class)."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._act, self._grad = None, None
        with torch.enable_grad():
            x = x.clone().requires_grad_(True)
            logits, _ = self.model(x, prior)
            probs = torch.softmax(logits.float(), 1)[0].detach().cpu().numpy()
            c = int(logits.argmax(1)) if target is None else int(target)
            logits[0, c].backward()
        act, grad = self._act.detach().float(), self._grad.detach().float()
        w = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * act).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam.cpu().numpy()
        rng = cam.max() - cam.min()
        cam = (cam - cam.min()) / rng if rng > 0 else np.zeros_like(cam)
        return cam.astype(np.float32), probs, c


def topk_mask(cam: np.ndarray, top_percent: float) -> np.ndarray:
    """Binary mask of the top ``top_percent`` % pixels of the CAM."""
    thr = np.percentile(cam, 100.0 - top_percent)
    return cam >= thr


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else float("nan")


def overlay(img_rgb_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    import cv2
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return (alpha * heat + (1 - alpha) * img_rgb_uint8).clip(0, 255).astype(np.uint8)
