"""Unit tests for metrics and statistical tests.

Synthetic predictions are used ONLY here, to verify the code; they never feed
any results table."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import metrics as M  # noqa: E402
from src.evaluation import prevalence as PV  # noqa: E402
from src.evaluation import statistical_tests as ST  # noqa: E402


def synthetic(n_per_class=60, k=5, noise=1.0, seed=0, pairs=False):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(k), n_per_class)
    logits = rng.normal(0, noise, (len(y), k))
    logits[np.arange(len(y)), y] += 1.5
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    pid = np.arange(len(y)).astype(str)
    if pairs:  # two images per patient for the first half
        half = len(y) // 2
        pid[1:half:2] = pid[0:half:2]
    return y, p.argmax(1), p, pid


# ---------------------------------------------------------------- metrics
def test_confusion_and_per_class_match_sklearn():
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
    y, pred, p, _ = synthetic()
    cm = M.confusion_matrix_counts(y, pred)
    assert np.array_equal(cm, confusion_matrix(y, pred, labels=range(5)))
    pc = M.per_class_from_cm(cm)
    np.testing.assert_allclose(pc["sensitivity"], recall_score(y, pred, average=None))
    np.testing.assert_allclose(pc["precision"], precision_score(y, pred, average=None, zero_division=0))
    np.testing.assert_allclose(pc["f1"], f1_score(y, pred, average=None, zero_division=0))
    assert M.compute_all_metrics(y, pred, p)["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))


def test_specificity_definition():
    cm = np.array([[8, 2], [1, 9]])
    pc = M.per_class_from_cm(cm)
    assert pc["specificity"][0] == pytest.approx(9 / 10)
    assert pc["specificity"][1] == pytest.approx(8 / 10)


def test_qwk_and_auc_match_sklearn():
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    y, pred, p, _ = synthetic(seed=3)
    assert M.quadratic_weighted_kappa(y, pred) == pytest.approx(cohen_kappa_score(y, pred, weights="quadratic"))
    assert M.auc_ovr_macro(y, p) == pytest.approx(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    yb = y >= 2
    assert M.binary_auc(yb, M.referable_score(p)) == pytest.approx(roc_auc_score(yb, p[:, 2:].sum(1)))


def test_auc_with_ties_midrank():
    assert M.binary_auc([1, 0, 1, 0], [0.5, 0.5, 0.9, 0.1]) == pytest.approx(0.875)


def test_balanced_identities():
    for seed in range(5):
        y, pred, p, _ = synthetic(n_per_class=106, seed=seed)
        m = M.compute_all_metrics(y, pred, p)
        assert m["accuracy"] == pytest.approx(m["macro_sensitivity"], abs=1e-12)
        assert m["macro_specificity"] == pytest.approx(1 - (1 - m["accuracy"]) / 4, abs=1e-12)
        for k in range(5):
            assert (m[f"sens_{k}"] * 106) == pytest.approx(round(m[f"sens_{k}"] * 106), abs=1e-9)


def test_original_table2_values_are_impossible_with_106_per_class():
    reported = [0.912, 0.847, 0.863, 0.831, 0.889]
    # a 3-decimal value is achievable iff some k/106 rounds to it
    achievable = [abs(s - round(s * 106) / 106) <= 0.0005 for s in reported]
    assert not any(achievable)
    assert np.mean(reported) == pytest.approx(0.8684)  # != reported accuracy 0.874


def test_referable_binary_metrics():
    y = np.array([0, 1, 2, 3, 4, 2])
    pred = np.array([0, 2, 2, 1, 4, 3])
    m = M.compute_all_metrics(y, pred, np.eye(5)[pred])
    assert m["ref_sensitivity"] == pytest.approx(3 / 4)  # grades 2,3,4,2 -> called 2,1,4,3
    assert m["ref_specificity"] == pytest.approx(1 / 2)  # grades 0,1 -> called 0,2


# ---------------------------------------------------------------- Wilson
def test_wilson_matches_statsmodels():
    from statsmodels.stats.proportion import proportion_confint
    for k, n in [(0, 10), (5, 10), (90, 106), (106, 106), (460, 530)]:
        lo, hi = ST.wilson_ci(k, n)
        elo, ehi = proportion_confint(k, n, method="wilson")
        assert lo == pytest.approx(elo, abs=1e-10) and hi == pytest.approx(ehi, abs=1e-10)


# ---------------------------------------------------------------- McNemar
def test_mcnemar_known_case():
    # b = 10, c = 2 -> p = 2 * sum_{k<=2} C(12,k)/2^12 = 158/4096
    a = np.array([1] * 10 + [0] * 2 + [1] * 30 + [0] * 5, bool)
    b = np.array([0] * 10 + [1] * 2 + [1] * 30 + [0] * 5, bool)
    r = ST.mcnemar_exact(a, b)
    assert (r["b"], r["c"]) == (10, 2)
    assert r["p_value"] == pytest.approx(158 / 4096)


def test_mcnemar_matches_statsmodels_and_degenerate():
    from statsmodels.stats.contingency_tables import mcnemar
    rng = np.random.default_rng(1)
    a, b = rng.random(200) < 0.8, rng.random(200) < 0.7
    r = ST.mcnemar_exact(a, b)
    tab = [[np.sum(a & b), np.sum(a & ~b)], [np.sum(~a & b), np.sum(~a & ~b)]]
    assert r["p_value"] == pytest.approx(mcnemar(tab, exact=True).pvalue)
    assert ST.mcnemar_exact(a, a)["p_value"] == 1.0


# ---------------------------------------------------------------- DeLong
def naive_delong(y, scores):
    """O(m n) DeLong et al. (1988) covariance matrix, straight from the definition."""
    y = np.asarray(y, bool)
    S = np.atleast_2d(scores)
    aucs, V10, V01 = [], [], []
    for s in S:
        x, z = s[y], s[~y]
        psi = (x[:, None] > z[None, :]) + 0.5 * (x[:, None] == z[None, :])
        aucs.append(psi.mean()); V10.append(psi.mean(1)); V01.append(psi.mean(0))
    V10, V01 = np.array(V10), np.array(V01)
    m, n = y.sum(), (~y).sum()
    cov = np.cov(V10) / m + np.cov(V01) / n
    return np.array(aucs), np.atleast_2d(cov)


def test_delong_hand_computed_case():
    # positives 0.8, 0.6, 0.4 ; negatives 0.5, 0.2
    # AUC = 5/6 ; S10 = 1/12, S01 = 1/18 ; Var = S10/3 + S01/2 = 1/18
    y = np.array([1, 1, 1, 0, 0])
    s = np.array([0.8, 0.6, 0.4, 0.5, 0.2])
    auc, var = ST.delong_variance(y, s)
    assert auc == pytest.approx(5 / 6)
    assert var == pytest.approx(1 / 18)


def test_fast_delong_equals_naive_with_ties():
    rng = np.random.default_rng(7)
    y = rng.random(150) < 0.3
    s1 = np.round(rng.random(150) + 0.5 * y, 1)  # many ties
    s2 = np.round(rng.random(150) + 0.3 * y, 2)
    aucs, cov = naive_delong(y, np.vstack([s1, s2]))
    a1, v1 = ST.delong_variance(y, s1)
    a2, v2 = ST.delong_variance(y, s2)
    assert (a1, a2) == pytest.approx(tuple(aucs))
    assert v1 == pytest.approx(cov[0, 0]) and v2 == pytest.approx(cov[1, 1])
    r = ST.delong_paired(y, s1, s2)
    var_diff = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    assert r["se"] == pytest.approx(np.sqrt(var_diff))
    from scipy.stats import norm
    assert r["p_value"] == pytest.approx(2 * norm.sf(abs((aucs[0] - aucs[1]) / np.sqrt(var_diff))))


def test_delong_degenerate_and_cluster_reduction():
    y, _, p, pid = synthetic(seed=2)
    r = ST.delong_paired(y == 1, p[:, 1], p[:, 1])
    assert r["difference"] == 0 and r["p_value"] == 1.0
    # singleton clusters -> identical to the unclustered DeLong
    r1 = ST.delong_paired(y == 1, p[:, 1], p[:, 2])
    r2 = ST.delong_paired(y == 1, p[:, 1], p[:, 2], clusters=pid)
    assert r1["se"] == pytest.approx(r2["se"])
    # perfect separation: zero variance
    assert ST.delong_variance([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])[1] == pytest.approx(0.0)


def test_delong_macro_matches_linear_combination():
    y, _, pa, _ = synthetic(seed=4)
    _, _, pb, _ = synthetic(seed=5)
    r = ST.delong_macro_paired(y, pa, pb)
    assert r["auc_a"] == pytest.approx(M.auc_ovr_macro(y, pa))
    assert r["auc_b"] == pytest.approx(M.auc_ovr_macro(y, pb))
    # K = 1 sanity: macro of a single class equals the binary test
    single = ST.delong_paired(y == 0, pa[:, 0], pb[:, 0])
    phi = [ST.auc_influence(y == 0, pa[:, 0])[1] - ST.auc_influence(y == 0, pb[:, 0])[1]]
    assert single["se"] == pytest.approx(np.sqrt(np.sum(phi[0] ** 2)))


def test_delong_type_one_error_is_nominal():
    rng = np.random.default_rng(11)
    rej = 0
    reps = 400
    for _ in range(reps):
        y = np.r_[np.ones(100), np.zeros(100)].astype(bool)
        base = rng.normal(0, 1, 200) + 0.8 * y
        s1 = base + rng.normal(0, 1, 200)
        s2 = base + rng.normal(0, 1, 200)  # same expected AUC
        rej += ST.delong_paired(y, s1, s2)["p_value"] < 0.05
    assert 0.02 <= rej / reps <= 0.09


# ---------------------------------------------------------------- bootstrap
def test_bootstrap_reproducible_and_stratified():
    y, _, _, pid = synthetic(n_per_class=20, pairs=True)
    d1 = ST.PatientBootstrap(y, pid, n_boot=50, seed=123)
    d2 = ST.PatientBootstrap(y, pid, n_boot=50, seed=123)
    d3 = ST.PatientBootstrap(y, pid, n_boot=50, seed=124)
    assert all(np.array_equal(a, b) for a, b in zip(d1.replicates, d2.replicates))
    assert not all(np.array_equal(a, b) for a, b in zip(d1.replicates, d3.replicates))
    assert d1.has_clusters
    # patients stay together: every drawn image's partner (same patient) is drawn equally often
    for rep in d1.replicates[:10]:
        counts = {}
        for i in rep:
            counts.setdefault(pid[i], []).append(i)
        for p_, idx in counts.items():
            members = np.flatnonzero(pid == p_)
            assert len(idx) % len(members) == 0
    # number of patients per stratum (worst grade) preserved
    strata_sizes = {s: len(v) for s, v in d1.strata.items()}
    for rep in d1.replicates[:10]:
        assert len(rep) >= sum(strata_sizes.values())


def test_bootstrap_ci_contains_estimate_and_bca():
    y, pred, p, pid = synthetic(seed=9)
    d = ST.PatientBootstrap(y, pid, n_boot=300, seed=1)
    fn = lambda idx: {"acc": float(np.mean(y[idx] == pred[idx])), "auc": M.auc_ovr_macro(y[idx], p[idx])}
    for method in ("percentile", "bca"):
        res = ST.bootstrap_ci(fn, d, method=method)
        for k in res:
            assert res[k]["ci_low"] <= res[k]["estimate"] <= res[k]["ci_high"]
    # percentile bootstrap CI for accuracy close to Wilson width
    res = ST.bootstrap_ci(fn, d)
    lo, hi = ST.wilson_ci(np.sum(y == pred), len(y))
    assert abs((res["acc"]["ci_high"] - res["acc"]["ci_low"]) - (hi - lo)) < 0.03


def test_paired_bootstrap_identical_models():
    y, pred, p, pid = synthetic(seed=10)
    d = ST.PatientBootstrap(y, pid, n_boot=200, seed=1)
    fn = lambda idx: {"acc": float(np.mean(y[idx] == pred[idx]))}
    r = ST.paired_bootstrap(fn, fn, d)["acc"]
    assert r["difference"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and r["p_value"] == 1.0


# ---------------------------------------------------------------- Holm
def test_holm_matches_statsmodels():
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.01, 0.04, 0.03, 0.005, 0.5, np.nan])
    adj = ST.holm_adjust(p)
    exp = multipletests(p[:-1], method="holm")[1]
    np.testing.assert_allclose(adj[:-1], exp)
    assert np.isnan(adj[-1])


def test_apply_holm_by_family():
    rs = [ST.TestResult("t", "e", "h", "A", "B", 10, 10, 0, 0, 0, p_value=pv, family=f)
          for pv, f in [(0.01, "x"), (0.04, "x"), (0.04, "y")]]
    ST.apply_holm(rs)
    assert [r.p_adjusted for r in rs] == pytest.approx([0.02, 0.04, 0.04])
    assert "m=2" in rs[0].correction and "m=1" in rs[2].correction


# ---------------------------------------------------------------- prevalence
def test_eyepacs_prior_and_bayes():
    assert sum(PV.EYEPACS_COUNTS) == 35126
    assert PV.EYEPACS_PRIOR[1] == pytest.approx(2443 / 35126)
    ppv, npv = PV.bayes_ppv_npv(0.9, 0.8, 0.1)
    assert ppv == pytest.approx(0.09 / (0.09 + 0.18))
    assert npv == pytest.approx(0.72 / (0.72 + 0.01))


def test_reweighting_balanced_prior_reproduces_test_metrics():
    y, pred, p, _ = synthetic(n_per_class=50, seed=12)
    cm = M.confusion_matrix_counts(y, pred)
    r = PV.reweighted_binary_metrics(cm, PV.DEFAULT_SCENARIOS["balanced_test"], (2, 3, 4))
    m = M.compute_all_metrics(y, pred, p)
    for key in ("sensitivity", "specificity", "ppv", "npv"):
        assert r[key] == pytest.approx(m[f"ref_{key}"])
    r1 = PV.reweighted_binary_metrics(cm, PV.EYEPACS_PRIOR, (1,))
    assert r1["prevalence"] == pytest.approx(2443 / 35126)
    assert r1["sensitivity"] == pytest.approx(m["sens_1"])
