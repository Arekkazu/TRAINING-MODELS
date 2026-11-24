"""Predictive values under target (screening) prevalences.

The test set is class-balanced, so its empirical PPV/NPV reflect an artificial
prevalence (20 % per grade; 60 % referable). Two adjustments are provided:

1. ``bayes_ppv_npv`` (two-class Bayes): with sensitivity Se, specificity Sp
   and prevalence pi,
       PPV = Se pi / (Se pi + (1 - Sp)(1 - pi)),
       NPV = Sp (1 - pi) / (Sp (1 - pi) + (1 - Se) pi).
   This assumes Sp transfers unchanged, which is not true when the negative
   group is a mixture of grades whose mix differs between test and target
   population (e.g. "mild vs rest": in screening the rest is mostly grade 0).

2. ``reweighted_binary_metrics`` (class-conditional reweighting, primary):
   with R[c, j] = P(pred = j | grade = c) estimated from the test confusion
   matrix and target grade distribution pi_c, the joint distribution is
   pi_c R[c, j]. Binary Se, Sp, PPV, NPV for any grouping of grades follow
   exactly. Assumption: the class-conditional prediction behaviour R is the
   same in the target population (no spectrum shift within a grade).
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np

# Kaggle/EyePACS 2015 training distribution (35,126 images), grades 0..4.
EYEPACS_COUNTS = (25810, 2443, 5292, 873, 708)
EYEPACS_PRIOR = tuple(np.asarray(EYEPACS_COUNTS) / np.sum(EYEPACS_COUNTS))

DEFAULT_SCENARIOS: Dict[str, Sequence[float]] = {
    "balanced_test": (0.2, 0.2, 0.2, 0.2, 0.2),
    "eyepacs_screening": EYEPACS_PRIOR,
}

# Binary tasks: name -> (positive grades, label)
BINARY_TASKS = {
    "mild_vs_rest": ((1,), "Mild NPDR (grade 1) vs all other grades"),
    "referable": ((2, 3, 4), "Referable DR (grade >= 2) vs grade <= 1"),
}


def bayes_ppv_npv(sensitivity: float, specificity: float, prevalence: float):
    se, sp, pi = float(sensitivity), float(specificity), float(prevalence)
    den_p = se * pi + (1 - sp) * (1 - pi)
    den_n = sp * (1 - pi) + (1 - se) * pi
    ppv = se * pi / den_p if den_p > 0 else float("nan")
    npv = sp * (1 - pi) / den_n if den_n > 0 else float("nan")
    return ppv, npv


def reweighted_binary_metrics(cm, prior: Sequence[float], positive: Iterable[int],
                              predicted_positive: Iterable[int] = None) -> Dict[str, float]:
    """Se/Sp/PPV/NPV of a binary grouping under target grade prior ``prior``.

    ``positive``: reference grades counted as disease; ``predicted_positive``:
    predicted grades counted as a positive call (defaults to ``positive``)."""
    cm = np.asarray(cm, dtype=float)
    k = cm.shape[0]
    rows = cm.sum(axis=1, keepdims=True)
    if np.any(rows == 0):
        return {key: float("nan") for key in ("sensitivity", "specificity", "ppv", "npv", "prevalence")}
    R = cm / rows
    pi = np.asarray(prior, dtype=float)
    pi = pi / pi.sum()
    joint = pi[:, None] * R
    pos = np.zeros(k, dtype=bool); pos[list(positive)] = True
    ppos = np.zeros(k, dtype=bool)
    ppos[list(predicted_positive if predicted_positive is not None else positive)] = True
    tp = joint[np.ix_(pos, ppos)].sum()
    fn = joint[np.ix_(pos, ~ppos)].sum()
    fp = joint[np.ix_(~pos, ppos)].sum()
    tn = joint[np.ix_(~pos, ~ppos)].sum()

    def div(a, b):
        return float(a / b) if b > 0 else float("nan")

    return {"sensitivity": div(tp, tp + fn), "specificity": div(tn, tn + fp),
            "ppv": div(tp, tp + fp), "npv": div(tn, tn + fn), "prevalence": float(tp + fn)}


def prevalence_table_fn(y_true, y_pred, scenarios: Dict[str, Sequence[float]] = None,
                        num_classes: int = 5):
    """Returns a function idx -> {f"{scenario}|{task}|{metric}": value} usable
    with ``bootstrap_ci`` (so CIs propagate the test-set uncertainty with the
    target prevalence held fixed)."""
    from .metrics import confusion_matrix_counts

    scenarios = scenarios or DEFAULT_SCENARIOS
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    def fn(idx):
        cm = confusion_matrix_counts(y_true[idx], y_pred[idx], num_classes)
        out = {}
        for sname, prior in scenarios.items():
            for tname, (pos, _) in BINARY_TASKS.items():
                r = reweighted_binary_metrics(cm, prior, pos)
                for mname, v in r.items():
                    out[f"{sname}|{tname}|{mname}"] = v
        return out

    return fn


def parse_prior(text: str) -> Sequence[float]:
    """Parse 'p0,p1,p2,p3,p4' (counts or proportions) into proportions."""
    vals = np.array([float(x) for x in text.split(",")])
    if np.any(vals < 0) or vals.sum() <= 0:
        raise ValueError(f"invalid prior: {text}")
    return tuple(vals / vals.sum())
