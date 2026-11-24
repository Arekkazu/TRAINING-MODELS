"""Classification metrics with explicit, formal definitions.

All functions operate on plain NumPy arrays (no torch dependency) so that the
statistical analysis can run from saved ``predictions_*.csv`` files alone.

Notation (K classes, labels 0..K-1, n images):
    C[i, j]  = number of images with true grade i predicted as grade j
               (rows = reference, columns = prediction; counts, not rates).
    n_i      = sum_j C[i, j]     (reference count of class i)
    TP_k     = C[k, k]
    FN_k     = n_k - TP_k
    FP_k     = sum_i C[i, k] - TP_k
    TN_k     = n - TP_k - FN_k - FP_k

    accuracy          = sum_k TP_k / n
    sensitivity_k     = TP_k / (TP_k + FN_k)        (recall, one-vs-rest)
    specificity_k     = TN_k / (TN_k + FP_k)
    precision_k       = TP_k / (TP_k + FP_k)        (PPV at test prevalence)
    F1_k              = 2 TP_k / (2 TP_k + FP_k + FN_k)
    macro-X           = (1/K) sum_k X_k             (unweighted mean)
    AUC_k (OvR)       = P(s_k(pos) > s_k(neg)) + 0.5 P(tie), Mann-Whitney
                        estimate with s_k = prob_k, positives = class k
    macro-AUC (OvR)   = (1/K) sum_k AUC_k
    QWK               = 1 - sum w_ij O_ij / sum w_ij E_ij,
                        w_ij = (i-j)^2/(K-1)^2, O = C/n,
                        E = outer(row marginals, column marginals)/n^2
    Referable DR      = binary task grade >= 2 vs grade <= 1;
                        score = prob_2 + prob_3 + prob_4,
                        decision = (argmax prediction >= 2).

Identity used as a sanity check: when every class has the same reference
count (balanced test set), accuracy = macro-sensitivity and
macro-specificity = 1 - (1 - accuracy)/(K - 1).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.stats import rankdata

NUM_CLASSES = 5
REFERABLE_MIN_GRADE = 2


# ---------------------------------------------------------------------------
# Core multiclass metrics
# ---------------------------------------------------------------------------
def confusion_matrix_counts(y_true, y_pred, num_classes: int = NUM_CLASSES) -> np.ndarray:
    """K x K confusion matrix of counts (rows = reference, cols = prediction)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.size and (y_true.min() < 0 or y_true.max() >= num_classes
                        or y_pred.min() < 0 or y_pred.max() >= num_classes):
        raise ValueError("labels outside 0..num_classes-1")
    idx = y_true * num_classes + y_pred
    return np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def _safe_div(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(np.broadcast(num, den).shape, np.nan)
    np.divide(num, den, out=out, where=den > 0)
    return out


def one_vs_rest_counts(cm: np.ndarray) -> Dict[str, np.ndarray]:
    """TP, FN, FP, TN per class from a confusion matrix of counts."""
    cm = np.asarray(cm)
    tp = np.diag(cm).astype(int)
    fn = cm.sum(axis=1) - tp
    fp = cm.sum(axis=0) - tp
    tn = cm.sum() - tp - fn - fp
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn}


def accuracy_from_cm(cm) -> float:
    cm = np.asarray(cm)
    n = cm.sum()
    return float(np.trace(cm) / n) if n > 0 else float("nan")


def per_class_from_cm(cm) -> Dict[str, np.ndarray]:
    """Per-class sensitivity, specificity, precision and F1 (one-vs-rest).

    Undefined ratios (zero denominator) are NaN, except F1 which is 0 when the
    class is present in the reference but never predicted (TP=0)."""
    c = one_vs_rest_counts(cm)
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    sens = _safe_div(tp, tp + fn)
    spec = _safe_div(tn, tn + fp)
    prec = _safe_div(tp, tp + fp)
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    f1 = np.where(np.isnan(f1) & ((tp + fn) > 0), 0.0, f1)
    return {"sensitivity": sens, "specificity": spec, "precision": prec, "f1": f1, **c}


def quadratic_weighted_kappa_from_cm(cm) -> float:
    """Cohen's kappa with quadratic weights w_ij = (i-j)^2/(K-1)^2."""
    cm = np.asarray(cm, dtype=float)
    k = cm.shape[0]
    n = cm.sum()
    if n == 0:
        return float("nan")
    i, j = np.indices((k, k))
    w = (i - j) ** 2 / (k - 1) ** 2
    expected = np.outer(cm.sum(axis=1), cm.sum(axis=0)) / n
    den = (w * expected).sum()
    if den == 0:
        return float("nan")
    return float(1.0 - (w * cm).sum() / den)


def quadratic_weighted_kappa(y_true, y_pred, num_classes: int = NUM_CLASSES) -> float:
    return quadratic_weighted_kappa_from_cm(confusion_matrix_counts(y_true, y_pred, num_classes))


def binary_auc(y_bin, score) -> float:
    """Mann-Whitney AUC with mid-rank handling of ties.

    AUC = (R_pos - m(m+1)/2) / (m n), R_pos = sum of mid-ranks of positives."""
    y_bin = np.asarray(y_bin).astype(bool)
    score = np.asarray(score, dtype=float)
    m = int(y_bin.sum())
    n = int((~y_bin).sum())
    if m == 0 or n == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y_bin].sum() - m * (m + 1) / 2.0) / (m * n))


def auc_ovr_per_class(y_true, proba, num_classes: int = NUM_CLASSES) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=int)
    proba = np.asarray(proba, dtype=float)
    return np.array([binary_auc(y_true == k, proba[:, k]) for k in range(num_classes)])


def auc_ovr_macro(y_true, proba, num_classes: int = NUM_CLASSES) -> float:
    return float(np.nanmean(auc_ovr_per_class(y_true, proba, num_classes)))


# ---------------------------------------------------------------------------
# Binary (referable DR) metrics
# ---------------------------------------------------------------------------
def referable_labels(grades, min_grade: int = REFERABLE_MIN_GRADE) -> np.ndarray:
    return (np.asarray(grades, dtype=int) >= min_grade).astype(int)


def referable_score(proba, min_grade: int = REFERABLE_MIN_GRADE) -> np.ndarray:
    return np.asarray(proba, dtype=float)[:, min_grade:].sum(axis=1)


def binary_counts(y_bin, pred_bin) -> Dict[str, int]:
    y = np.asarray(y_bin).astype(bool)
    p = np.asarray(pred_bin).astype(bool)
    return {"tp": int((y & p).sum()), "fn": int((y & ~p).sum()),
            "fp": int((~y & p).sum()), "tn": int((~y & ~p).sum())}


def binary_metrics(y_bin, pred_bin, score=None) -> Dict[str, float]:
    c = binary_counts(y_bin, pred_bin)
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    out = {
        "sensitivity": float(_safe_div(tp, tp + fn)),
        "specificity": float(_safe_div(tn, tn + fp)),
        "ppv": float(_safe_div(tp, tp + fp)),
        "npv": float(_safe_div(tn, tn + fn)),
        "prevalence": float(_safe_div(tp + fn, tp + fn + fp + tn)),
        **{k: float(v) for k, v in c.items()},
    }
    if score is not None:
        out["auc"] = binary_auc(y_bin, score)
    return out


# ---------------------------------------------------------------------------
# All-in-one
# ---------------------------------------------------------------------------
def compute_all_metrics(y_true, y_pred, proba: Optional[np.ndarray] = None,
                        num_classes: int = NUM_CLASSES) -> Dict[str, float]:
    """Flat dict of every point metric used in the tables.

    Keys: accuracy, macro_sensitivity, macro_specificity, macro_precision,
    macro_f1, qwk, auc_macro, sens_k/spec_k/prec_k/f1_k/auc_k for each class,
    ref_sensitivity, ref_specificity, ref_ppv, ref_npv, ref_auc, n."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = confusion_matrix_counts(y_true, y_pred, num_classes)
    pc = per_class_from_cm(cm)
    out: Dict[str, float] = {
        "n": float(len(y_true)),
        "accuracy": accuracy_from_cm(cm),
        "macro_sensitivity": float(np.nanmean(pc["sensitivity"])),
        "macro_specificity": float(np.nanmean(pc["specificity"])),
        "macro_precision": float(np.nanmean(pc["precision"])),
        "macro_f1": float(np.nanmean(pc["f1"])),
        "qwk": quadratic_weighted_kappa_from_cm(cm),
    }
    for k in range(num_classes):
        out[f"sens_{k}"] = float(pc["sensitivity"][k])
        out[f"spec_{k}"] = float(pc["specificity"][k])
        out[f"prec_{k}"] = float(pc["precision"][k])
        out[f"f1_{k}"] = float(pc["f1"][k])
    yr = referable_labels(y_true)
    pr = (y_pred >= REFERABLE_MIN_GRADE).astype(int)
    rb = binary_metrics(yr, pr, referable_score(proba) if proba is not None else None)
    for key in ("sensitivity", "specificity", "ppv", "npv"):
        out[f"ref_{key}"] = rb[key]
    if proba is not None:
        aucs = auc_ovr_per_class(y_true, proba, num_classes)
        for k in range(num_classes):
            out[f"auc_{k}"] = float(aucs[k])
        out["auc_macro"] = float(np.nanmean(aucs))
        out["ref_auc"] = rb["auc"]
    return out


def is_balanced(y_true, num_classes: int = NUM_CLASSES) -> bool:
    counts = np.bincount(np.asarray(y_true, dtype=int), minlength=num_classes)
    return bool(counts.min() == counts.max() and counts.min() > 0)


# ---------------------------------------------------------------------------
# Legacy API (kept for scripts/evaluate_model.py, run_ablation_study.py and
# training code). torch is imported lazily so the statistics do not need it.
# ---------------------------------------------------------------------------
def _to_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def calculate_accuracy(y_true, y_pred):
    return accuracy_from_cm(confusion_matrix_counts(_to_numpy(y_true), _to_numpy(y_pred)))


def calculate_f1_score(y_true, y_pred, average="macro"):
    from sklearn.metrics import f1_score
    return f1_score(_to_numpy(y_true), _to_numpy(y_pred), average=average, zero_division=0)


def calculate_auc_roc(y_true, y_pred_proba, num_classes=NUM_CLASSES):
    y_true = _to_numpy(y_true)
    proba = _to_numpy(y_pred_proba)
    if num_classes > 2:
        return auc_ovr_macro(y_true, proba, num_classes)
    return binary_auc(y_true == 1, proba[:, 1])


def calculate_sensitivity_class_1(y_true, y_pred):
    pc = per_class_from_cm(confusion_matrix_counts(_to_numpy(y_true), _to_numpy(y_pred)))
    return float(pc["sensitivity"][1])


def dice_coefficient(pred, target, smooth=1e-5):
    """Soft Dice between two maps (any shape, flattened)."""
    p = _to_numpy(pred).astype(float).ravel()
    t = _to_numpy(target).astype(float).ravel()
    return float((2.0 * (p * t).sum() + smooth) / (p.sum() + t.sum() + smooth))


def iou_score(pred, target, smooth=1e-5):
    """Soft IoU between two maps (any shape, flattened)."""
    p = _to_numpy(pred).astype(float).ravel()
    t = _to_numpy(target).astype(float).ravel()
    inter = (p * t).sum()
    return float((inter + smooth) / ((p + t - p * t).sum() + smooth))


def calculate_attention_alignment_metrics(attention_maps, anatomical_priors, threshold=0.5):
    """Mean Dice/IoU between binarised channel-mean attention maps and the prior
    resized (bilinear) to each map's resolution. Returns (mean_dice, mean_iou)."""
    if not attention_maps or anatomical_priors is None:
        return float("nan"), float("nan")
    import torch.nn.functional as F

    dices, ious = [], []
    for att_map in attention_maps.values():
        prior = F.interpolate(anatomical_priors, size=att_map.shape[2:],
                              mode="bilinear", align_corners=False)
        att = att_map.mean(dim=1, keepdim=True) if att_map.shape[1] > 1 else att_map
        att_b = (att > threshold).float()
        pri_b = (prior > threshold).float()
        dices.append(dice_coefficient(att_b, pri_b))
        ious.append(iou_score(att_b, pri_b))
    return float(np.mean(dices)), float(np.mean(ious))
