"""Confidence intervals and paired hypothesis tests.

Contents
--------
* ``wilson_ci``                 Wilson score interval for a binomial proportion.
* ``PatientBootstrap``          class-stratified cluster (patient) bootstrap design.
* ``bootstrap_ci``              percentile / BCa intervals for any metric vector.
* ``paired_bootstrap``          bootstrap of differences between two models
                                evaluated on the same images (same resamples).
* ``mcnemar_exact``             exact (binomial) McNemar test on discordant pairs.
* ``auc_influence``             AUC + per-image DeLong structural components
                                (Sun & Xu 2014 mid-rank algorithm, O(N log N)).
* ``delong_paired``             paired DeLong test for two correlated AUCs,
                                optionally cluster-robust (Obuchowski 1997).
* ``delong_macro_paired``       same for the macro one-vs-rest AUC.
* ``holm_adjust`` / ``apply_holm``  Holm-Bonferroni step-down correction.
* ``TestResult``                uniform record: H0, groups, n, statistic, raw
                                and adjusted p-values, resampling unit, correction.

References
----------
DeLong ER, DeLong DM, Clarke-Pearson DL. Biometrics 1988;44:837-845.
Sun X, Xu W. IEEE Signal Process Lett 2014;21:1389-1393.
Obuchowski NA. Biometrics 1997;53:567-578.
Holm S. Scand J Stat 1979;6:65-70.
Efron B. J Am Stat Assoc 1987;82:171-185 (BCa).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
from scipy import stats
from scipy.stats import rankdata


# ---------------------------------------------------------------------------
# Result record
# ---------------------------------------------------------------------------
@dataclass
class TestResult:
    test: str
    endpoint: str
    h0: str
    group_a: str
    group_b: str
    n_images: int
    n_patients: int
    estimate_a: float
    estimate_b: float
    difference: float
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    statistic: float = float("nan")
    p_value: float = float("nan")
    p_adjusted: float = float("nan")
    family: str = ""
    resampling_unit: str = ""
    correction: str = "none"
    extra: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        d = asdict(self)
        extra = d.pop("extra")
        d.update({f"x_{k}": v for k, v in extra.items()})
        return d


# ---------------------------------------------------------------------------
# Wilson interval
# ---------------------------------------------------------------------------
def wilson_ci(k: float, n: float, alpha: float = 0.05):
    """Wilson score interval for k successes out of n (NaN if n == 0)."""
    if n <= 0:
        return float("nan"), float("nan")
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(max(0.0, centre - half)), float(min(1.0, centre + half))


# ---------------------------------------------------------------------------
# Patient-level, class-stratified bootstrap
# ---------------------------------------------------------------------------
class PatientBootstrap:
    """Resampling design: patients are drawn with replacement *within strata*.

    The stratum of a patient is the highest reference grade among their images
    (worst eye), so that the number of patients per stratum is preserved in
    every replicate and all images of a drawn patient enter together. When
    every patient has a single image this is the ordinary class-stratified
    image bootstrap. Replicate index arrays are generated once from ``seed`` so
    that every model evaluated on the same images uses identical resamples
    (paired bootstrap).
    """

    def __init__(self, y_true, patient_ids, n_boot: int = 2000, seed: int = 2026,
                 stratify: bool = True):
        y = np.asarray(y_true, dtype=int)
        pid = np.asarray(patient_ids).astype(str)
        if y.shape != pid.shape:
            raise ValueError("y_true and patient_ids must have the same length")
        self.n = len(y)
        self.n_boot = int(n_boot)
        self.seed = seed
        uniq, inv = np.unique(pid, return_inverse=True)
        self.n_patients = len(uniq)
        order = np.argsort(inv, kind="stable")
        bounds = np.flatnonzero(np.diff(inv[order])) + 1
        self.patient_images: List[np.ndarray] = np.split(order, bounds)
        pat_stratum = np.array([y[ix].max() for ix in self.patient_images])
        if not stratify:
            pat_stratum[:] = 0
        self.strata = {s: np.flatnonzero(pat_stratum == s) for s in np.unique(pat_stratum)}
        self._sizes = np.array([len(ix) for ix in self.patient_images])
        rng = np.random.default_rng(seed)
        self.replicates: List[np.ndarray] = [self._draw(rng) for _ in range(self.n_boot)]

    @property
    def has_clusters(self) -> bool:
        return bool(self._sizes.max() > 1)

    def _draw(self, rng) -> np.ndarray:
        chosen = [rng.choice(p, size=len(p), replace=True) for p in self.strata.values()]
        pats = np.concatenate(chosen)
        return np.concatenate([self.patient_images[p] for p in pats])

    def jackknife(self) -> Iterable[np.ndarray]:
        """Leave-one-patient-out index arrays (for the BCa acceleration)."""
        all_idx = np.arange(self.n)
        for ix in self.patient_images:
            mask = np.ones(self.n, dtype=bool)
            mask[ix] = False
            yield all_idx[mask]


def _as_vector(res) -> (np.ndarray, Optional[List[str]]):
    if isinstance(res, dict):
        keys = list(res.keys())
        return np.array([res[k] for k in keys], dtype=float), keys
    return np.atleast_1d(np.asarray(res, dtype=float)), None


def bootstrap_ci(stat_fn: Callable[[np.ndarray], object], design: PatientBootstrap,
                 alpha: float = 0.05, method: str = "percentile") -> Dict[str, Dict[str, float]]:
    """CIs for every component returned by ``stat_fn(index_array)``.

    ``stat_fn`` receives an integer index array (into the original images) and
    returns a dict ``{metric: value}`` (or an array). Returns
    ``{metric: {estimate, ci_low, ci_high, se}}``. NaN replicates (e.g. a metric
    undefined in a resample) are dropped per metric. ``method`` is
    ``"percentile"`` or ``"bca"`` (bias-corrected and accelerated with a
    leave-one-patient-out jackknife).
    """
    point, keys = _as_vector(stat_fn(np.arange(design.n)))
    boots = np.vstack([_as_vector(stat_fn(ix))[0] for ix in design.replicates])
    if keys is None:
        keys = [str(i) for i in range(len(point))]
    lo_q, hi_q = np.full(len(point), alpha / 2), np.full(len(point), 1 - alpha / 2)
    if method == "bca":
        jack = np.vstack([_as_vector(stat_fn(ix))[0] for ix in design.jackknife()])
        for j in range(len(point)):
            b = boots[:, j][~np.isnan(boots[:, j])]
            jk = jack[:, j][~np.isnan(jack[:, j])]
            if len(b) == 0 or np.isnan(point[j]):
                continue
            prop = (np.sum(b < point[j]) + 0.5 * np.sum(b == point[j])) / len(b)
            prop = min(max(prop, 1.0 / (len(b) + 1)), len(b) / (len(b) + 1))
            z0 = stats.norm.ppf(prop)
            d = jk.mean() - jk
            den = 6.0 * (np.sum(d ** 2) ** 1.5)
            a = np.sum(d ** 3) / den if den > 0 else 0.0
            for q_arr, q in ((lo_q, alpha / 2), (hi_q, 1 - alpha / 2)):
                zq = stats.norm.ppf(q)
                q_arr[j] = stats.norm.cdf(z0 + (z0 + zq) / (1 - a * (z0 + zq)))
    elif method != "percentile":
        raise ValueError("method must be 'percentile' or 'bca'")
    out = {}
    for j, k in enumerate(keys):
        b = boots[:, j][~np.isnan(boots[:, j])]
        if len(b) == 0:
            out[k] = {"estimate": float(point[j]), "ci_low": np.nan, "ci_high": np.nan, "se": np.nan}
            continue
        out[k] = {"estimate": float(point[j]),
                  "ci_low": float(np.quantile(b, lo_q[j])),
                  "ci_high": float(np.quantile(b, hi_q[j])),
                  "se": float(b.std(ddof=1)) if len(b) > 1 else np.nan}
    return out


def paired_bootstrap(stat_a: Callable[[np.ndarray], object], stat_b: Callable[[np.ndarray], object],
                     design: PatientBootstrap, alpha: float = 0.05) -> Dict[str, Dict[str, float]]:
    """Bootstrap of the difference ``stat_a - stat_b`` on identical resamples.

    Two-sided p-value from the bootstrap distribution of the difference
    (percentile-interval inversion): p = 2 min{(1+#(d*<=0))/(B+1), (1+#(d*>=0))/(B+1)},
    capped at 1. H0: the two models have equal population value of the metric.
    """
    pa, keys = _as_vector(stat_a(np.arange(design.n)))
    pb, _ = _as_vector(stat_b(np.arange(design.n)))
    if keys is None:
        keys = [str(i) for i in range(len(pa))]
    diffs = np.vstack([_as_vector(stat_a(ix))[0] - _as_vector(stat_b(ix))[0]
                       for ix in design.replicates])
    out = {}
    for j, k in enumerate(keys):
        d = diffs[:, j][~np.isnan(diffs[:, j])]
        B = len(d)
        if B == 0:
            out[k] = {"estimate_a": pa[j], "estimate_b": pb[j], "difference": pa[j] - pb[j],
                      "ci_low": np.nan, "ci_high": np.nan, "p_value": np.nan, "n_boot": 0}
            continue
        p = 2 * min((1 + np.sum(d <= 0)) / (B + 1), (1 + np.sum(d >= 0)) / (B + 1))
        out[k] = {"estimate_a": float(pa[j]), "estimate_b": float(pb[j]),
                  "difference": float(pa[j] - pb[j]),
                  "ci_low": float(np.quantile(d, alpha / 2)),
                  "ci_high": float(np.quantile(d, 1 - alpha / 2)),
                  "p_value": float(min(1.0, p)), "n_boot": B}
    return out


# ---------------------------------------------------------------------------
# McNemar
# ---------------------------------------------------------------------------
def mcnemar_exact(correct_a, correct_b) -> Dict[str, float]:
    """Exact two-sided McNemar test.

    b = #(A correct, B wrong), c = #(A wrong, B correct). Under H0 (equal
    marginal proportions of correct classification) b ~ Binomial(b + c, 1/2);
    p = min(1, 2 P(X <= min(b, c))). Returns b, c, the test statistic
    (min(b, c)) and p."""
    a = np.asarray(correct_a).astype(bool)
    bb = np.asarray(correct_b).astype(bool)
    if a.shape != bb.shape:
        raise ValueError("paired vectors must have equal length")
    b = int(np.sum(a & ~bb))
    c = int(np.sum(~a & bb))
    n_disc = b + c
    p = 1.0 if n_disc == 0 else float(min(1.0, 2.0 * stats.binom.cdf(min(b, c), n_disc, 0.5)))
    return {"b": b, "c": c, "n_discordant": n_disc, "statistic": float(min(b, c)), "p_value": p,
            "acc_a": float(a.mean()) if a.size else np.nan,
            "acc_b": float(bb.mean()) if bb.size else np.nan}


# ---------------------------------------------------------------------------
# DeLong (fast, Sun & Xu 2014) with optional cluster-robust variance
# ---------------------------------------------------------------------------
def auc_influence(y_bin, score):
    """AUC and per-image scaled DeLong structural components.

    Using mid-ranks (Sun & Xu 2014): for positive i, V10_i = (R_i^Z - R_i^X)/n,
    the fraction of negatives scored below it (ties 1/2); for negative j,
    V01_j = 1 - (R_j^Z - R_j^Y)/m. The returned ``phi`` is
        phi_i = (V10_i - AUC)/sqrt(m(m-1))  for positives,
        phi_j = (V01_j - AUC)/sqrt(n(n-1))  for negatives,
    so that sum(phi**2) = S10/m + S01/n is exactly the DeLong variance, and for
    two scores on the same images sum(phi_a*phi_b) is exactly the DeLong
    covariance. Summing phi within clusters before squaring gives the
    cluster-robust (Obuchowski 1997) variance."""
    y = np.asarray(y_bin).astype(bool)
    s = np.asarray(score, dtype=float)
    m, n = int(y.sum()), int((~y).sum())
    if m < 2 or n < 2:
        return float("nan"), np.full(len(y), np.nan)
    tz = rankdata(s)
    tx = rankdata(s[y])
    ty = rankdata(s[~y])
    auc = (tz[y].sum() - m * (m + 1) / 2.0) / (m * n)
    v10 = (tz[y] - tx) / n
    v01 = 1.0 - (tz[~y] - ty) / m
    phi = np.empty(len(y))
    phi[y] = (v10 - auc) / np.sqrt(m * (m - 1))
    phi[~y] = (v01 - auc) / np.sqrt(n * (n - 1))
    return float(auc), phi


def _variance_from_phi(phi, clusters=None) -> float:
    if clusters is None:
        return float(np.sum(phi ** 2))
    _, inv = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    return float(np.sum(np.bincount(inv, weights=phi) ** 2))


def delong_variance(y_bin, score, clusters=None):
    auc, phi = auc_influence(y_bin, score)
    return auc, _variance_from_phi(phi, clusters)


def delong_ci(y_bin, score, alpha: float = 0.05, clusters=None):
    """Wald CI for a single AUC with DeLong variance (clipped to [0, 1])."""
    auc, var = delong_variance(y_bin, score, clusters)
    z = stats.norm.ppf(1 - alpha / 2)
    se = np.sqrt(var)
    return auc, float(max(0.0, auc - z * se)), float(min(1.0, auc + z * se))


def _delong_from_phis(auc_a, auc_b, phi_a, phi_b, clusters, alpha):
    diff = auc_a - auc_b
    var = _variance_from_phi(phi_a - phi_b, clusters)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    if var <= 0:
        z, p = (0.0, 1.0) if diff == 0 else (np.inf * np.sign(diff), 0.0)
        se = 0.0
    else:
        se = np.sqrt(var)
        z = diff / se
        p = float(2 * stats.norm.sf(abs(z)))
    return {"auc_a": auc_a, "auc_b": auc_b, "difference": diff, "se": float(se),
            "z": float(z), "p_value": float(p),
            "ci_low": float(diff - z_crit * se), "ci_high": float(diff + z_crit * se)}


def delong_paired(y_bin, score_a, score_b, clusters=None, alpha: float = 0.05):
    """Paired DeLong test, H0: AUC_a = AUC_b (same images, same reference).

    z = (AUC_a - AUC_b) / sqrt(Var_a + Var_b - 2 Cov_ab). With ``clusters``
    (patient ids) the variance is computed by summing structural components
    within patient, which reduces exactly to DeLong when every patient has
    one image."""
    auc_a, phi_a = auc_influence(y_bin, score_a)
    auc_b, phi_b = auc_influence(y_bin, score_b)
    return _delong_from_phis(auc_a, auc_b, phi_a, phi_b, clusters, alpha)


def delong_macro_paired(y_true, proba_a, proba_b, num_classes: int = 5, clusters=None,
                        alpha: float = 0.05):
    """Paired DeLong test for the macro one-vs-rest AUC, (1/K) sum_k AUC_k.

    The macro AUC is a linear combination of K correlated AUCs on the same
    images; its influence components are the averages of the per-class ones,
    so between-class covariances are accounted for."""
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(proba_a, dtype=float)
    pb = np.asarray(proba_b, dtype=float)
    aa, ab, fa, fb = [], [], [], []
    for k in range(num_classes):
        a1, p1 = auc_influence(y == k, pa[:, k])
        a2, p2 = auc_influence(y == k, pb[:, k])
        aa.append(a1); ab.append(a2); fa.append(p1); fb.append(p2)
    return _delong_from_phis(float(np.mean(aa)), float(np.mean(ab)),
                             np.mean(fa, axis=0), np.mean(fb, axis=0), clusters, alpha)


# ---------------------------------------------------------------------------
# Multiplicity
# ---------------------------------------------------------------------------
def holm_adjust(pvalues: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (NaNs are left as NaN and
    do not count towards the family size)."""
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pv[idx])
        adj[idx] = min(1.0, running)
    out[ok] = adj
    return out


def apply_holm(results: List[TestResult]) -> List[TestResult]:
    """Adjust in place within each ``family``; records the family size."""
    fams: Dict[str, List[TestResult]] = {}
    for r in results:
        fams.setdefault(r.family, []).append(r)
    for fam, rs in fams.items():
        adj = holm_adjust([r.p_value for r in rs])
        m = int(np.sum(~np.isnan([r.p_value for r in rs])))
        for r, a in zip(rs, adj):
            r.p_adjusted = float(a)
            r.correction = f"Holm-Bonferroni (family '{fam}', m={m})"
    return results
