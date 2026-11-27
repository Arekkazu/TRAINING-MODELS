"""End-to-end analysis of saved predictions (``predictions_{val,test}.csv``).

Used by ``scripts/analyze_results.py``. Every number written to
``results/tables`` is computed here from the prediction files; nothing is
typed by hand.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import metrics as M
from . import prevalence as PV
from . import quality as Q
from .statistical_tests import (PatientBootstrap, TestResult, apply_holm, bootstrap_ci,
                                delong_ci, delong_macro_paired, delong_paired, mcnemar_exact,
                                paired_bootstrap, wilson_ci)

K = M.NUM_CLASSES
PROB_COLS = [f"prob_{k}" for k in range(K)]
REQUIRED_COLS = ["image_id", "patient_id", "grade", "pred", *PROB_COLS]
CLASS_NAMES = {0: "No DR", 1: "Mild NPDR", 2: "Moderate NPDR", 3: "Severe NPDR", 4: "PDR"}

# Proportion-type metrics -> function(cm) returning (k, n) for the Wilson interval.
def _wilson_counts(cm: np.ndarray) -> Dict[str, Tuple[int, int]]:
    c = M.one_vs_rest_counts(cm)
    out = {"accuracy": (int(np.trace(cm)), int(cm.sum()))}
    for k in range(cm.shape[0]):
        tp, fn, fp, tn = (int(c[x][k]) for x in ("tp", "fn", "fp", "tn"))
        out[f"sens_{k}"] = (tp, tp + fn)
        out[f"spec_{k}"] = (tn, tn + fp)
        out[f"prec_{k}"] = (tp, tp + fp)
    ref = np.arange(cm.shape[0]) >= M.REFERABLE_MIN_GRADE
    tp = int(cm[np.ix_(ref, ref)].sum()); fn = int(cm[np.ix_(ref, ~ref)].sum())
    fp = int(cm[np.ix_(~ref, ref)].sum()); tn = int(cm[np.ix_(~ref, ~ref)].sum())
    out.update({"ref_sensitivity": (tp, tp + fn), "ref_specificity": (tn, tn + fp),
                "ref_ppv": (tp, tp + fp), "ref_npv": (tn, tn + fn)})
    return out


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------
_SEED_SUFFIX = re.compile(r"([_\-.]?(seed|s)[_\-]?\d+)$", re.IGNORECASE)


def strip_seed(exp_id: str) -> str:
    return _SEED_SUFFIX.sub("", str(exp_id)) or str(exp_id)


def find_prediction_files(dirs: Sequence[str], split: str = "test") -> List[Path]:
    """``dirs`` may hold directories (searched for predictions_<split>.csv) or files.

    A file stands for the ``test`` split (e.g. predictions_external.csv); for any
    other split its sibling predictions_<split>.csv is used when it exists, so a
    file is never compared with itself (final audit F1)."""
    files: List[Path] = []
    for d in dirs:
        p = Path(d)
        if p.is_file():
            if split == "test":
                files.append(p)
            else:
                sib = p.parent / f"predictions_{split}.csv"
                if sib.exists() and sib.resolve() != p.resolve():
                    files.append(sib)
        else:
            files.extend(sorted(p.rglob(f"predictions_{split}.csv")))
    return sorted(set(files))


def load_predictions(files: Sequence[Path], label_map: Optional[Dict[str, str]] = None,
                     label_from: str = "exp_id") -> pd.DataFrame:
    frames = []
    for f in files:
        df = pd.read_csv(f)
        missing = [c for c in REQUIRED_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"{f}: missing columns {missing}")
        if "exp_id" not in df.columns:
            df["exp_id"] = f.parent.name
        if "model" not in df.columns:
            df["model"] = df["exp_id"]
        if "seed" not in df.columns or df["seed"].isna().all():
            df["seed"] = 0
        df["source_file"] = str(f)
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=REQUIRED_COLS + ["label", "seed"])
    df = pd.concat(frames, ignore_index=True)
    df["image_id"] = df["image_id"].astype(str)
    df["patient_id"] = df["patient_id"].astype(str)
    df["grade"] = df["grade"].astype(int)
    df["pred"] = df["pred"].astype(int)
    df["seed"] = df["seed"].astype(int)
    base = df[label_from].astype(str) if label_from in df.columns else df["exp_id"].astype(str)
    df["label"] = base.map(strip_seed) if label_from == "exp_id" else base
    if label_map:
        df["label"] = df["label"].map(lambda x: label_map.get(x, x))
    return df


@dataclass
class Run:
    label: str
    seed: int
    df: pd.DataFrame  # sorted by image_id

    @property
    def y(self):
        return self.df["grade"].to_numpy()

    @property
    def pred(self):
        return self.df["pred"].to_numpy()

    @property
    def proba(self):
        return self.df[PROB_COLS].to_numpy(dtype=float)

    @property
    def patients(self):
        return self.df["patient_id"].to_numpy()


def split_runs(df: pd.DataFrame) -> Dict[Tuple[str, int], Run]:
    runs = {}
    for (label, seed), g in df.groupby(["label", "seed"], sort=True):
        runs[(label, int(seed))] = Run(label, int(seed), g.sort_values("image_id").reset_index(drop=True))
    return runs


def validate_run(run: Run, tol: float = 1e-3) -> List[str]:
    w = []
    d = run.df
    tag = f"[{run.label} seed={run.seed}]"
    if d["image_id"].duplicated().any():
        w.append(f"{tag} duplicated image_id: {int(d['image_id'].duplicated().sum())}")
    if not d["grade"].between(0, K - 1).all() or not d["pred"].between(0, K - 1).all():
        w.append(f"{tag} grade/pred outside 0..{K-1}")
    s = run.proba.sum(axis=1)
    if np.any(np.abs(s - 1) > tol):
        w.append(f"{tag} probabilities do not sum to 1 for {int(np.sum(np.abs(s-1) > tol))} rows (max dev {np.max(np.abs(s-1)):.2e})")
    mism = int(np.sum(run.proba.argmax(axis=1) != run.pred))
    if mism:
        w.append(f"{tag} pred != argmax(prob) for {mism} images (pred column used for decisions)")
    if "split" in d.columns and (d["split"].astype(str) != "test").any():
        w.append(f"{tag} split column contains values other than 'test'")
    n_img_per_pat = d.groupby("patient_id").size()
    if n_img_per_pat.max() > 1:
        w.append(f"{tag} INFO {int((n_img_per_pat > 1).sum())} patients contribute >1 image "
                 f"(max {int(n_img_per_pat.max())}); McNemar/Wilson assume independent images, "
                 f"patient bootstrap and cluster-robust DeLong account for clustering")
    return w


def identity_checks(run: Run, met: Dict[str, float], eps: float = 1e-9) -> List[str]:
    """Algebraic identities that must hold; violations indicate a pipeline bug."""
    w = []
    tag = f"[{run.label} seed={run.seed}]"
    cm = M.confusion_matrix_counts(run.y, run.pred)
    counts = cm.sum(axis=1)
    if cm.sum() != len(run.y):
        w.append(f"{tag} FAIL confusion matrix total != n")
    for k in range(K):
        if counts[k] and abs(met[f"sens_{k}"] * counts[k] - round(met[f"sens_{k}"] * counts[k])) > 1e-6:
            w.append(f"{tag} FAIL sens_{k}*n_{k} not an integer")
    if M.is_balanced(run.y):
        if abs(met["accuracy"] - met["macro_sensitivity"]) > eps:
            w.append(f"{tag} FAIL balanced test but accuracy != mean sensitivity")
        expected = 1 - (1 - met["accuracy"]) / (K - 1)
        if abs(met["macro_specificity"] - expected) > eps:
            w.append(f"{tag} FAIL balanced test but macro-specificity != 1-(1-acc)/(K-1)")
    else:
        w.append(f"{tag} INFO test set not balanced (counts {counts.tolist()}): accuracy != "
                 f"macro-sensitivity in general")
    return w


def check_val_test_overlap(val_df: pd.DataFrame, test_df: pd.DataFrame) -> List[str]:
    w = []
    for label, g in test_df.groupby("label"):
        v = val_df[val_df["label"] == label]
        if v.empty:
            continue
        shared_p = set(v["patient_id"]) & set(g["patient_id"])
        shared_i = set(v["image_id"]) & set(g["image_id"])
        if shared_p or shared_i:
            w.append(f"[{label}] FAIL val/test share {len(shared_p)} patients and {len(shared_i)} images")
    return w


# ---------------------------------------------------------------------------
# Per-run evaluation
# ---------------------------------------------------------------------------
class DesignCache:
    """One bootstrap design per distinct test image set (ensures pairing)."""

    def __init__(self, n_boot: int, seed: int):
        self.n_boot, self.seed, self._c = n_boot, seed, {}

    def get(self, run: Run) -> PatientBootstrap:
        key = hash(tuple(run.df["image_id"]))
        if key not in self._c:
            self._c[key] = PatientBootstrap(run.y, run.patients, self.n_boot, self.seed)
        return self._c[key]


def metric_fn(run: Run):
    y, p, pr = run.y, run.pred, run.proba
    return lambda idx: M.compute_all_metrics(y[idx], p[idx], pr[idx])


def evaluate_run(run: Run, design: Optional[PatientBootstrap], ci_method: str = "percentile",
                 alpha: float = 0.05) -> pd.DataFrame:
    """Long table: metric, estimate, Wilson CI (proportions), bootstrap CI, preferred CI."""
    met = M.compute_all_metrics(run.y, run.pred, run.proba)
    cm = M.confusion_matrix_counts(run.y, run.pred)
    wc = _wilson_counts(cm)
    boot = bootstrap_ci(metric_fn(run), design, alpha, ci_method) if design is not None else {}
    rows = []
    for name, est in met.items():
        if name == "n":
            continue
        r = {"label": run.label, "seed": run.seed, "metric": name, "estimate": est,
             "n_images": len(run.y), "n_patients": run.df["patient_id"].nunique()}
        if name in wc:
            k, n = wc[name]
            r.update(k=k, denominator=n)
            r["wilson_low"], r["wilson_high"] = wilson_ci(k, n, alpha)
        if name in boot:
            r["boot_low"], r["boot_high"] = boot[name]["ci_low"], boot[name]["ci_high"]
        if name in wc:
            r["ci_low"], r["ci_high"], r["ci_method"] = r["wilson_low"], r["wilson_high"], "Wilson"
        elif name in boot:
            r["ci_low"], r["ci_high"] = r["boot_low"], r["boot_high"]
            r["ci_method"] = f"patient-stratified bootstrap ({ci_method}, B={design.n_boot})"
        yb = s = None
        if name == "ref_auc":
            yb, s = run.y >= M.REFERABLE_MIN_GRADE, M.referable_score(run.proba)
        elif re.fullmatch(r"auc_\d", name):
            k = int(name[-1])
            yb, s = run.y == k, run.proba[:, k]
        if yb is not None:
            _, lo, hi = delong_ci(yb, s, alpha, run.patients if _has_clusters(run) else None)
            r["delong_low"], r["delong_high"] = lo, hi
        rows.append(r)
    return pd.DataFrame(rows)


def _has_clusters(run: Run) -> bool:
    return bool(run.df["patient_id"].duplicated().any())


def aggregate_seeds(point_rows: pd.DataFrame) -> pd.DataFrame:
    """Mean, SD (ddof=1) and number of seeds per label x metric."""
    g = point_rows.groupby(["label", "metric"])["estimate"]
    out = g.agg(mean="mean", sd=lambda s: s.std(ddof=1) if len(s) > 1 else np.nan,
                n_seeds="count").reset_index()
    return out


# ---------------------------------------------------------------------------
# Paired comparisons
# ---------------------------------------------------------------------------
PRIMARY_ENDPOINTS = ("accuracy", "sens_1", "auc_macro", "qwk")
SECONDARY_ENDPOINTS = ("macro_f1", "ref_sensitivity", "ref_auc", "auc_0", "auc_1", "auc_2", "auc_3", "auc_4")


def align_runs(a: Run, b: Run) -> Tuple[Run, Run, List[str]]:
    w = []
    ids = sorted(set(a.df["image_id"]) & set(b.df["image_id"]))
    if len(ids) != len(a.df) or len(ids) != len(b.df):
        w.append(f"[{a.label} vs {b.label}] image sets differ ({len(a.df)} vs {len(b.df)}); "
                 f"using the {len(ids)} shared images")
    da = a.df[a.df["image_id"].isin(ids)].sort_values("image_id").reset_index(drop=True)
    db = b.df[b.df["image_id"].isin(ids)].sort_values("image_id").reset_index(drop=True)
    if not np.array_equal(da["grade"].to_numpy(), db["grade"].to_numpy()):
        raise ValueError(f"{a.label} vs {b.label}: reference grades differ for the same images")
    return Run(a.label, a.seed, da), Run(b.label, b.seed, db), w


def compare_runs(a: Run, b: Run, design: PatientBootstrap, family_primary: str,
                 family_secondary: Optional[str], alpha: float = 0.05,
                 endpoints_primary: Sequence[str] = PRIMARY_ENDPOINTS,
                 endpoints_secondary: Sequence[str] = SECONDARY_ENDPOINTS) -> List[TestResult]:
    """All paired tests of model a vs model b on identical images."""
    y = a.y
    pats = a.patients
    clusters = pats if _has_clusters(a) else None
    n_img, n_pat = len(y), len(np.unique(pats))
    unit = "patient (class-stratified)" if design.has_clusters else "image (class-stratified)"
    boot = paired_bootstrap(metric_fn(a), metric_fn(b), design, alpha)
    ca, cb = a.pred == y, b.pred == y
    out: List[TestResult] = []

    def add(endpoint, family):
        bt = boot[endpoint]
        common = dict(endpoint=endpoint, group_a=a.label, group_b=b.label, n_images=n_img,
                      n_patients=n_pat, estimate_a=bt["estimate_a"], estimate_b=bt["estimate_b"],
                      difference=bt["difference"], ci_low=bt["ci_low"], ci_high=bt["ci_high"],
                      family=family, resampling_unit=f"{unit}, B={design.n_boot} (CI of difference)")
        if endpoint == "accuracy":
            mc = mcnemar_exact(ca, cb)
            out.append(TestResult(test="McNemar exact (binomial)",
                                  h0="P(A correct) = P(B correct) on the test images",
                                  statistic=mc["statistic"], p_value=mc["p_value"],
                                  extra={"b_A_only_correct": mc["b"], "c_B_only_correct": mc["c"],
                                         "boot_p": bt["p_value"]}, **common))
        elif re.fullmatch(r"sens_\d", endpoint):
            k = int(endpoint[-1])
            m = y == k
            mc = mcnemar_exact(ca[m], cb[m])
            common["n_images"] = int(m.sum())
            common["n_patients"] = int(len(np.unique(pats[m])))
            out.append(TestResult(test=f"McNemar exact (binomial), grade-{k} images only",
                                  h0=f"Sensitivity for grade {k} equal for A and B",
                                  statistic=mc["statistic"], p_value=mc["p_value"],
                                  extra={"b_A_only_correct": mc["b"], "c_B_only_correct": mc["c"],
                                         "boot_p": bt["p_value"]}, **common))
        elif endpoint == "ref_sensitivity":
            m = y >= M.REFERABLE_MIN_GRADE
            mc = mcnemar_exact((a.pred >= 2)[m], (b.pred >= 2)[m])
            common["n_images"] = int(m.sum())
            common["n_patients"] = int(len(np.unique(pats[m])))
            out.append(TestResult(test="McNemar exact (binomial), referable images only",
                                  h0="Referable-DR sensitivity equal for A and B",
                                  statistic=mc["statistic"], p_value=mc["p_value"],
                                  extra={"b_A_only_correct": mc["b"], "c_B_only_correct": mc["c"],
                                         "boot_p": bt["p_value"]}, **common))
        elif endpoint == "auc_macro":
            d = delong_macro_paired(y, a.proba, b.proba, K, clusters, alpha)
            out.append(TestResult(test="Paired DeLong, macro one-vs-rest AUC" + (" (cluster-robust)" if clusters is not None else ""),
                                  h0="Macro OvR AUC_A = AUC_B", statistic=d["z"], p_value=d["p_value"],
                                  extra={"delong_ci_low": d["ci_low"], "delong_ci_high": d["ci_high"],
                                         "boot_p": bt["p_value"]}, **common))
        elif re.fullmatch(r"auc_\d", endpoint) or endpoint == "ref_auc":
            if endpoint == "ref_auc":
                yb = y >= M.REFERABLE_MIN_GRADE
                sa, sb = M.referable_score(a.proba), M.referable_score(b.proba)
                h0 = "Referable-DR AUC_A = AUC_B"
            else:
                k = int(endpoint[-1])
                yb, sa, sb = y == k, a.proba[:, k], b.proba[:, k]
                h0 = f"OvR AUC for grade {k}: AUC_A = AUC_B"
            d = delong_paired(yb, sa, sb, clusters, alpha)
            out.append(TestResult(test="Paired DeLong (Sun & Xu)" + (" (cluster-robust)" if clusters is not None else ""),
                                  h0=h0, statistic=d["z"], p_value=d["p_value"],
                                  extra={"delong_ci_low": d["ci_low"], "delong_ci_high": d["ci_high"],
                                         "boot_p": bt["p_value"]}, **common))
        else:
            out.append(TestResult(test="Paired bootstrap of the difference",
                                  h0=f"{endpoint}_A = {endpoint}_B", statistic=float("nan"),
                                  p_value=bt["p_value"], **common))

    for e in endpoints_primary:
        add(e, family_primary)
    if family_secondary:
        for e in endpoints_secondary:
            add(e, family_secondary)
    return out


# ---------------------------------------------------------------------------
# Seed-aggregated (primary) analysis
# ---------------------------------------------------------------------------
class SeedAggregate:
    """Seed-aggregated estimates and comparisons with a two-level bootstrap.

    Estimand: the expected value of a metric for a configuration over training
    randomness (seeds), on the test population. Point estimate = mean of the
    metric over that configuration's seeds. Uncertainty: in each replicate,
    patients are resampled with the shared class-stratified ``PatientBootstrap``
    design (identical for every model, so comparisons are paired at the image
    level) and, independently for each configuration, its seeds are resampled
    with replacement; the replicate value is the mean metric over the drawn
    seeds. Both sources of variation (test sample, training seed) therefore
    enter the CI. Differences A - B use the same patient resample;
    two-sided p = 2 min{(1+#(d*<=0))/(B+1), (1+#(d*>=0))/(B+1)}.

    All runs must share the same test images (checked).
    """

    def __init__(self, runs: Dict[Tuple[str, int], Run], design: PatientBootstrap, seed: int = 2026):
        self.design = design
        self.by_label: Dict[str, List[Run]] = {}
        ref_ids = None
        for (label, _), r in sorted(runs.items()):
            ids = tuple(r.df["image_id"])
            if ref_ids is None:
                ref_ids = ids
            elif ids != ref_ids:
                raise ValueError(f"SeedAggregate: run {label} s{r.seed} has a different test image set")
            self.by_label.setdefault(label, []).append(r)
        self.keys = None
        self._point: Dict[Tuple[str, int], np.ndarray] = {}
        self._boot: Dict[Tuple[str, int], np.ndarray] = {}
        for label, rs in self.by_label.items():
            for r in rs:
                f = metric_fn(r)
                met = f(np.arange(design.n))
                met.pop("n", None)
                if self.keys is None:
                    self.keys = list(met.keys())
                self._point[(label, r.seed)] = np.array([met[k] for k in self.keys], float)
                self._boot[(label, r.seed)] = np.vstack(
                    [np.array([v for k, v in f(ix).items() if k != "n"], float) for ix in design.replicates])
        rng = np.random.default_rng(seed)
        # seed draws per label and replicate, fixed once so every comparison reuses them
        self._draws = {label: rng.integers(len(rs), size=(design.n_boot, len(rs)))
                       for label, rs in self.by_label.items()}

    def n_seeds(self, label: str) -> int:
        return len(self.by_label[label])

    def seeds(self, label: str) -> List[int]:
        return [r.seed for r in self.by_label[label]]

    def point(self, label: str) -> np.ndarray:
        return np.mean([self._point[(label, r.seed)] for r in self.by_label[label]], axis=0)

    def replicates(self, label: str) -> np.ndarray:
        """[B, n_metrics]: mean over resampled seeds of the metric on each patient resample."""
        rs = self.by_label[label]
        stack = np.stack([self._boot[(label, r.seed)] for r in rs])  # [S, B, M]
        d = self._draws[label]                                          # [B, S]
        b_idx = np.arange(self.design.n_boot)[:, None]
        return np.nanmean(stack[d, b_idx], axis=1) if len(rs) > 1 else stack[0]

    def summary(self, alpha: float = 0.05) -> pd.DataFrame:
        rows = []
        for label in self.by_label:
            pt, rep = self.point(label), self.replicates(label)
            for j, k in enumerate(self.keys):
                b = rep[:, j][~np.isnan(rep[:, j])]
                rows.append({"label": label, "metric": k, "estimate": pt[j], "n_seeds": self.n_seeds(label),
                             "seeds": " ".join(map(str, self.seeds(label))),
                             "ci_low": float(np.quantile(b, alpha / 2)) if len(b) else np.nan,
                             "ci_high": float(np.quantile(b, 1 - alpha / 2)) if len(b) else np.nan})
        return pd.DataFrame(rows)

    def compare(self, a: str, b: str, family_primary: str, family_secondary: Optional[str],
                alpha: float = 0.05, endpoints_primary: Sequence[str] = PRIMARY_ENDPOINTS,
                endpoints_secondary: Sequence[str] = SECONDARY_ENDPOINTS) -> List[TestResult]:
        pa, pb = self.point(a), self.point(b)
        d_all = self.replicates(a) - self.replicates(b)
        r0 = self.by_label[a][0]
        n_img, n_pat = len(r0.y), int(r0.df["patient_id"].nunique())
        unit = ("patients (class-stratified) x seeds" if self.design.has_clusters
                else "images (class-stratified) x seeds")
        out = []
        for endpoints, fam in ((endpoints_primary, family_primary), (endpoints_secondary, family_secondary)):
            if not fam:
                continue
            for e in endpoints:
                j = self.keys.index(e)
                d = d_all[:, j][~np.isnan(d_all[:, j])]
                B = len(d)
                p = (min(1.0, 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1)))
                     if B else np.nan)
                out.append(TestResult(
                    test="Two-level bootstrap (patients x seeds) of the seed-mean difference", endpoint=e,
                    h0=f"Seed-averaged {e}: A = B", group_a=a, group_b=b, n_images=n_img, n_patients=n_pat,
                    estimate_a=float(pa[j]), estimate_b=float(pb[j]), difference=float(pa[j] - pb[j]),
                    ci_low=float(np.quantile(d, alpha / 2)) if B else np.nan,
                    ci_high=float(np.quantile(d, 1 - alpha / 2)) if B else np.nan,
                    p_value=float(p), family=fam,
                    resampling_unit=f"{unit}, B={self.design.n_boot}",
                    extra={"n_seeds_a": self.n_seeds(a), "n_seeds_b": self.n_seeds(b),
                           "seeds_a": " ".join(map(str, self.seeds(a))),
                           "seeds_b": " ".join(map(str, self.seeds(b)))}))
        return out


# ---------------------------------------------------------------------------
# Quality strata
# ---------------------------------------------------------------------------
def quality_analysis(runs: Dict[str, Run], quality_test: pd.DataFrame, thresholds: Dict[str, tuple],
                     reference: Optional[str], comparators: Sequence[str], alpha: float = 0.05):
    qt = Q.assign_strata(quality_test.assign(image_id=quality_test["image_id"].astype(str)), thresholds)
    rows, tests = [], []
    for label, run in runs.items():
        d = run.df.merge(qt, on="image_id", how="left")
        for m in thresholds:
            for s in Q.STRATA:
                sub = d[d[f"{m}_stratum"] == s]
                y, p = sub["grade"].to_numpy(), sub["pred"].to_numpy()
                if len(sub) == 0:
                    continue
                k_acc = int((y == p).sum())
                g1 = y == 1
                k1 = int((p[g1] == 1).sum())
                rf = y >= 2
                kr = int((p[rf] >= 2).sum())
                row = {"label": label, "seed": run.seed, "quality_metric": m, "stratum": s,
                       "threshold_low": thresholds[m][0], "threshold_high": thresholds[m][1],
                       "n_images": len(sub), "n_grade1": int(g1.sum()), "n_referable": int(rf.sum()),
                       "accuracy": k_acc / len(sub), "sens_1": k1 / g1.sum() if g1.sum() else np.nan,
                       "ref_sensitivity": kr / rf.sum() if rf.sum() else np.nan}
                row["accuracy_low"], row["accuracy_high"] = wilson_ci(k_acc, len(sub), alpha)
                row["sens_1_low"], row["sens_1_high"] = wilson_ci(k1, g1.sum(), alpha)
                row["ref_sensitivity_low"], row["ref_sensitivity_high"] = wilson_ci(kr, rf.sum(), alpha)
                rows.append(row)
    missing = int(qt.set_index("image_id").reindex(next(iter(runs.values())).df["image_id"]).isna().any(axis=1).sum()) if runs else 0
    if reference in runs:
        ref = runs[reference]
        for comp in comparators:
            if comp not in runs or comp == reference:
                continue
            a, b, _ = align_runs(ref, runs[comp])
            d = a.df.merge(qt, on="image_id", how="left")
            for m in thresholds:
                for s in Q.STRATA:
                    mask = (d[f"{m}_stratum"] == s).to_numpy()
                    y = a.y[mask]
                    for ep, sel in (("accuracy", np.ones(mask.sum(), bool)), ("sens_1", y == 1)):
                        ca = (a.pred[mask] == y)[sel]
                        cb = (b.pred[mask] == y)[sel]
                        if len(ca) == 0:
                            continue
                        mc = mcnemar_exact(ca, cb)
                        tests.append(TestResult(
                            test="McNemar exact (binomial)", endpoint=f"{ep} | {m}={s}",
                            h0=f"{ep} equal for A and B within the {s}-{m} tertile",
                            group_a=a.label, group_b=b.label, n_images=int(len(ca)),
                            n_patients=int(len(np.unique(a.patients[mask][sel]))),
                            estimate_a=float(ca.mean()), estimate_b=float(cb.mean()),
                            difference=float(ca.mean() - cb.mean()), statistic=mc["statistic"],
                            p_value=mc["p_value"], family="quality",
                            resampling_unit="none (exact test on discordant pairs)",
                            extra={"b_A_only_correct": mc["b"], "c_B_only_correct": mc["c"]}))
    return pd.DataFrame(rows), tests, missing


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def fmt(x, d=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def fmt_ci(est, lo, hi, d=3):
    if est is None or np.isnan(est):
        return "--"
    if lo is None or np.isnan(lo):
        return fmt(est, d)
    return f"{est:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def fmt_p(p):
    if p is None or np.isnan(p):
        return "--"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def fmt_msd(mean, sd, d=3):
    if np.isnan(mean):
        return "--"
    return f"{mean:.{d}f}" + ("" if np.isnan(sd) else f" ± {sd:.{d}f}")


_TEX_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
            "$": r"\$", "{": r"\{", "}": r"\}", "≥": r"$\geq$", "≤": r"$\leq$",
            "±": r"$\pm$", "<": r"$<$", ">": r"$>$", "−": r"$-$",
            "Δ": r"$\Delta$", "κ": r"$\kappa$"}


def tex_escape(s) -> str:
    """Escape plain text for LaTeX, character by character."""
    return "".join(_TEX_ESC.get(ch, ch) for ch in str(s))


def df_to_latex(df: pd.DataFrame, caption: str, label: str, notes: str = "") -> str:
    cols = list(df.columns)
    spec = "l" + "c" * (len(cols) - 1)
    lines = ["\\begin{table}[htbp]", "\\centering", "\\small", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
             " & ".join(tex_escape(c) for c in cols) + " \\\\", "\\midrule"]
    for _, r in df.iterrows():
        lines.append(" & ".join(tex_escape(v) for v in r.tolist()) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if notes:
        lines.append(f"\\par\\smallskip\\footnotesize {tex_escape(notes)}")
    lines.append("\\end{table}")
    return "\n".join(lines) + "\n"


def write_table(df: pd.DataFrame, out_dir: Path, name: str, caption: str = "", notes: str = "",
                latex_df: Optional[pd.DataFrame] = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / f"{name}.tex").write_text(
        df_to_latex(latex_df if latex_df is not None else df, caption, f"tab:{name}", notes),
        encoding="utf-8")


def read_quantization(path: Path) -> pd.DataFrame:
    """Flattens ``quantization.json`` (dict of variant -> fields, or list of records)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "variants" in data:
        data = data["variants"]
    if isinstance(data, dict):
        recs = []
        for k, v in data.items():
            if isinstance(v, dict):
                recs.append({"variant": k, **pd.json_normalize(v).iloc[0].to_dict()})
        data = recs
    return pd.DataFrame(data)
