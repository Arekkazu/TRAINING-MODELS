"""Light-weight metrics for training logs only (not for the paper's tables;
those are computed from predictions_*.csv by src/evaluation)."""

from __future__ import annotations

import numpy as np


def confusion(y_true, y_pred, num_classes: int = 5) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(np.asarray(y_true, int), np.asarray(y_pred, int)):
        cm[t, p] += 1
    return cm


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean()) if len(y_true) else float("nan")


def per_class_sensitivity(y_true, y_pred, num_classes: int = 5) -> list[float]:
    cm = confusion(y_true, y_pred, num_classes)
    n = cm.sum(axis=1)
    return [float(cm[c, c] / n[c]) if n[c] else float("nan") for c in range(num_classes)]
