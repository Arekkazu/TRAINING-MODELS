"""Experimental reinforcement (results/localization_ddr/PROTOCOL.md): statistics and DDR scoring."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from src.evaluation.small_sample import (bootstrap_p, equivalence, holm_decisions, image_t,  # noqa: E402
                                         mc_interval, variance_t)

PER_IMAGE = ROOT / "results/localization_idrid/per_image"
D4 = ROOT / "results/localization_idrid/tables/localization_seed_bootstrap.csv"


def test_d4_table_is_reproduced():
    """New code, published settings (3 seeds, B = 2000) -> published table."""
    from localization_seed_bootstrap import analyse
    old = pd.read_csv(D4)
    old = old[old["n_boot"] == 2000]
    new = analyse(PER_IMAGE, "idrid", (42, 43, 44), 2000, 2026)
    m = old.merge(new, on=["family", "endpoint", "group_b"], suffixes=("_o", "_n"), validate="one_to_one")
    assert len(m) == len(old) == 55
    for c in ("mean_diff", "ci_low", "ci_high", "p_value", "p_adjusted"):
        np.testing.assert_allclose(m[f"{c}_o"], m[f"{c}_n"], atol=1e-12, err_msg=c)


def test_planning_t_values():
    """p-values quoted in the protocol."""
    def load(c):
        return np.stack([pd.read_csv(PER_IMAGE / f"{c}_s{s}.csv").query("map == 'gradcam_dr'")
                         .sort_values("image_id")["auroc_lesions"].to_numpy() for s in (42, 43, 44)])
    a = load("A4")
    assert image_t(a, load("DRFNetBaseline"))["t_p"] == pytest.approx(0.0893, abs=5e-4)
    assert image_t(a, load("MARRNetMedical"))["t_p"] == pytest.approx(0.0009, abs=1e-4)


def test_variance_t_reduces_to_welch():
    x, y = [1.0, 2.0, 4.0, 3.0], [2.0, 5.0, 7.0]
    r = variance_t(np.mean(x) - np.mean(y), 0.0, 10, x, y)
    w = stats.ttest_ind(x, y, equal_var=False)
    assert r["t_p"] == pytest.approx(w.pvalue) and r["t_df"] == pytest.approx(w.df)


def test_mc_interval_and_decisions():
    lo, hi = mc_interval(2 / 20001, 20000)
    assert lo == 0 and 2 / 20001 < hi < 5e-4
    lo, hi = mc_interval(0.05, 20000)
    assert lo < 0.05 < hi
    assert holm_decisions([1e-4, 0.0249, 0.6], 20000) == ["significant", "unresolved", "not significant"]
    assert holm_decisions([0.9, 1e-4], 20000) == ["not significant", "significant"]
    # an unresolved step blocks later rejections
    assert holm_decisions([0.0249, 0.03], 20000) == ["unresolved", "unresolved"]
    assert bootstrap_p(np.ones(1999)) == pytest.approx(2 / 2000)


def test_equivalence_needs_both_methods():
    d = np.random.default_rng(0).normal(0, 0.005, 20000)
    assert equivalence(d, -0.01, 0.01, 0.02)["equivalent"]
    r = equivalence(d, -0.03, 0.01, 0.02)
    assert not r["equivalent"] and r["min_margin"] == pytest.approx(0.03)


def test_ddr_metric_row_matches_idrid():
    from localization_ddr import metric_row
    from localization_idrid import _metric_row
    rng = np.random.default_rng(3)
    h, w = 90, 130
    m = {k: rng.random((h, w)) < 0.02 for k in ("MA", "HE", "EX", "OD")}
    m["SE"] = np.zeros((h, w), bool)
    m["lesions"] = m["MA"] | m["HE"] | m["EX"]
    m["fov"] = np.hypot(*(np.mgrid[:h, :w] - np.array([h / 2, w / 2])[:, None, None])) < 60
    for sal in (np.round(rng.random((h, w)), 2), np.zeros((h, w))):
        a, b = metric_row(sal, m, 3), _metric_row(sal, m, rng.random((h, w)), 3)
        for k in a:
            assert a[k] == pytest.approx(b[k], nan_ok=True), k


def test_duplicate_pairs():
    from localization_ddr import duplicate_pairs
    d = pd.DataFrame({"image_id": ["a", "b", "c"], "sha1": ["1", "2", "3"],
                      "phash": ["0" * 16, "0" * 15 + "3", "f" * 16]})
    r = duplicate_pairs(d, d, True)
    assert r[["ddr_id", "other_id", "distance"]].values.tolist() == [["a", "b", 2]]
    o = pd.DataFrame({"image_id": ["x"], "sha1": ["3"], "phash": ["0" * 16]})
    r = duplicate_pairs(d, o, False)
    assert set(r["ddr_id"]) == {"a", "b", "c"} and r.set_index("ddr_id").loc["c", "same_sha1"]


def test_wilcoxon_keeps_prespecified_seeds():
    from localization_idrid import select_seeds
    df = pd.DataFrame({"config": ["A4", "A4", "uniform"], "seed": [42, 45, -1]})
    assert select_seeds(df)["seed"].tolist() == [42, -1]


def _fundus(background):
    h, w = 600, 900
    yy, xx = np.mgrid[:h, :w]
    img = np.full((h, w, 3), background, np.uint8)
    img[np.hypot(yy - 300, xx - 450) < 290] = (150, 80, 40)
    return img


def test_ddr_bbox_corrects_only_grey_background():
    from localization_ddr import ddr_bbox
    from src.data.io import fov_bbox
    img = _fundus(0)
    assert ddr_bbox(img) == (fov_bbox(img), False)
    grey = _fundus(17)
    assert fov_bbox(grey) == (0, 0, 900, 600)
    box, corrected = ddr_bbox(grey)
    assert corrected and max(abs(a - b) for a, b in zip(box, fov_bbox(img))) <= 6
    full = np.full((600, 900, 3), 120, np.uint8)         # retina up to the corners
    assert ddr_bbox(full) == ((0, 0, 900, 600), False)


def test_qwk_matches_sklearn_and_saved_metrics():
    from sklearn.metrics import cohen_kappa_score
    from equivalence_qwk import qwk_replicates
    rng = np.random.default_rng(0)
    y, p = rng.integers(5, size=300), rng.integers(5, size=300)
    ix = rng.integers(300, size=(3, 300))
    np.testing.assert_allclose(qwk_replicates(y, p, ix),
                               [cohen_kappa_score(y[i], p[i], weights="quadratic") for i in ix])
    saved = pd.read_csv(ROOT / "results/tables/metrics_by_seed.csv").query("metric == 'qwk' and label == 'A4'")
    for r in saved.itertuples():
        d = pd.read_csv(ROOT / f"results/runs/A4_s{r.seed}/predictions_test.csv")
        assert qwk_replicates(d["grade"], d["pred"], [np.arange(len(d))])[0] == pytest.approx(r.estimate, abs=1e-9)


def test_image_subset_for_sensitivity():
    from localization_seed_bootstrap import analyse
    ids = pd.read_csv(PER_IMAGE / "A4_s42.csv")["image_id"].unique()[:40]
    r = analyse(PER_IMAGE, "idrid", (42, 43, 44), 200, 2026, set(ids))
    assert (r["n_images"] == 40).all()
