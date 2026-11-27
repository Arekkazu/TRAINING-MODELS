"""Tests for quality measures and the end-to-end table pipeline.

Synthetic predictions/images are used ONLY to test the code."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation import analysis as A  # noqa: E402
from src.evaluation import quality as Q  # noqa: E402


def fundus(h=512, w=736, bright=120, blur=0, seed=0):
    import cv2
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    tex = (rng.random((h, w)) * 60).astype(np.uint8)
    for c, f in enumerate((1.0, 0.6, 0.3)):
        img[..., c] = np.clip(bright * f + tex, 0, 255)
    mask = np.zeros((h, w), np.uint8)
    cv2.circle(mask, (w // 2, h // 2), int(h * 0.48), 1, -1)
    img[mask == 0] = 0
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
        img[mask == 0] = 0
    return img


def test_quality_measures_monotonic():
    sharp = Q.quality_measures(fundus())
    blurred = Q.quality_measures(fundus(blur=3))
    dark = Q.quality_measures(fundus(bright=60))
    assert blurred["sharpness"] < sharp["sharpness"]
    assert dark["illumination"] < sharp["illumination"]
    assert 0.3 < sharp["fov_fraction"] < 0.9
    assert sharp["contrast"] > 0


def test_tercile_thresholds_from_train_only():
    train = pd.DataFrame({"image_id": range(9), "sharpness": np.arange(9.0),
                          "illumination": np.arange(9.0), "contrast": np.arange(9.0)})
    thr = Q.tercile_thresholds(train)
    assert thr["sharpness"] == pytest.approx((8 / 3, 16 / 3))
    test = pd.DataFrame({"image_id": ["a", "b", "c"], "sharpness": [0, 4, 100.0],
                         "illumination": [0, 4, 100.0], "contrast": [0, 4, np.nan]})
    s = Q.assign_strata(test, thr)
    assert list(s["sharpness_stratum"]) == ["low", "medium", "high"]
    assert pd.isna(s["contrast_stratum"].iloc[2])


def test_strip_seed():
    assert A.strip_seed("A4_seed42") == "A4"
    assert A.strip_seed("baseline_agcnn_s7") == "baseline_agcnn"
    assert A.strip_seed("A4-s1") == "A4"
    assert A.strip_seed("CSANetMedical") == "CSANetMedical"


def test_tex_escape():
    assert A.tex_escape("a_b & 5% ± ≥") == r"a\_b \& 5\% $\pm$ $\geq$"


def write_preds(d: Path, exp_id, model, seed, skill, n_per_class=30, pairs=True, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    y = np.repeat(np.arange(5), n_per_class)
    pid = np.array([f"p{i}" for i in range(len(y))])
    if pairs:
        pid[1::7] = pid[0::7][: len(pid[1::7])]
    logits = rng.normal(0, 1, (len(y), 5))
    logits[np.arange(len(y)), y] += skill
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    df = pd.DataFrame({"image_id": [f"img{i:04d}" for i in range(len(y))], "patient_id": pid,
                       "source": "eyepacs", "eye": "left", "grade": y, "pred": p.argmax(1),
                       **{f"prob_{k}": p[:, k] for k in range(5)},
                       "model": model, "exp_id": exp_id, "seed": seed, "split": "test"})
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / "predictions_test.csv", index=False)
    return df


def test_end_to_end_pipeline(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import analyze_results

    res = tmp_path / "results"
    for s, rs in ((42, 1), (43, 2)):
        write_preds(res / f"A4_s{s}", "A4", "CSANetMedical", s, 2.0, rng_seed=rs)
        write_preds(res / f"A0_s{s}", "A0", "EfficientNetB3Plain", s, 1.2, rng_seed=10 + rs)
        write_preds(res / f"base_agcnn_s{s}", "base_agcnn", "AGCNNMedical", s, 1.0, rng_seed=20 + rs)
    import json
    (res / "A4_s42" / "quantization.json").write_text(json.dumps(
        {"fp32": {"accuracy": 0.8, "size_mb": 40.1}, "int8": {"accuracy": 0.79, "size_mb": 11.0}}))
    q = pd.read_csv(res / "A4_s42" / "predictions_test.csv")
    q.loc[:5, "pred"] = (q.loc[:5, "pred"] + 1) % 5
    q.to_csv(res / "A4_s42" / "predictions_test_int8.csv", index=False)
    qtr = pd.DataFrame({"image_id": [f"t{i}" for i in range(300)],
                        **{m: np.random.default_rng(1).random(300) for m in Q.QUALITY_METRICS}})
    qte = pd.DataFrame({"image_id": [f"img{i:04d}" for i in range(150)],
                        **{m: np.random.default_rng(2).random(150) for m in Q.QUALITY_METRICS}})
    qtr.to_csv(tmp_path / "qtr.csv", index=False)
    qte.to_csv(tmp_path / "qte.csv", index=False)
    out = tmp_path / "tables"
    rc = analyze_results.main([
        "--baselines", str(res / "A4_s42"), str(res / "A4_s43"), str(res / "base_agcnn_s42"), str(res / "base_agcnn_s43"),
        "--ablation", str(res / "A4_s42"), str(res / "A4_s43"), str(res / "A0_s42"), str(res / "A0_s43"),
        "--proposed", "A4", "--out", str(out), "--n-boot", "100",
        "--quality-train", str(tmp_path / "qtr.csv"), "--quality-test", str(tmp_path / "qte.csv"),
        "--strict"])
    assert rc == 0
    for name in ("table_main_A4.csv", "table_main_A4.tex", "confusion_A4.csv", "table_overall.csv",
                 "table_baselines.csv", "table_ablation.csv", "table_prevalence.csv", "table_quality.csv",
                 "comparisons_all.csv", "comparisons_by_seed.csv", "table_deployment.csv", "deployment_tests.csv",
                 "table2_A4.tex", "metrics_long.csv", "checks.txt"):
        assert (out / name).exists(), name
    comp = pd.read_csv(out / "comparisons_all.csv")
    assert {"h0", "group_a", "group_b", "n_images", "statistic", "p_value", "p_adjusted",
            "family", "resampling_unit", "correction"} <= set(comp.columns)
    assert (comp["p_adjusted"] >= comp["p_value"] - 1e-12).all()
    assert set(comp["family"]) >= {"baselines-primary", "ablation-primary", "quality"}
    cm = pd.read_csv(out / "confusion_A4.csv")
    assert cm.iloc[:, 1:].to_numpy().sum() == 150
    checks = (out / "checks.txt").read_text()
    assert "0 FAIL" in checks
    long = pd.read_csv(out / "metrics_long.csv")
    a4 = long[long["label"] == "A4"].set_index("metric")
    assert a4.loc["accuracy", "estimate"] == pytest.approx(a4.loc["macro_sensitivity", "estimate"])
    # seed-aggregated primary analysis + single-seed sensitivity families
    assert (out / "metrics_seed_aggregated.csv").exists()
    assert set(comp["family"]) >= {"baselines-seed42-primary", "ablation-seed42-primary"}
    prim = comp[comp["family"] == "ablation-primary"]
    assert prim["test"].str.startswith("Two-level bootstrap").all()
    agg = pd.read_csv(out / "metrics_seed_aggregated.csv").set_index(["label", "metric"])
    by_seed = pd.read_csv(out / "metrics_by_seed.csv")
    mean_acc = by_seed[(by_seed.label == "A4") & (by_seed.metric == "accuracy")]["estimate"].mean()
    assert agg.loc[("A4", "accuracy"), "estimate"] == pytest.approx(mean_acc)
    assert agg.loc[("A4", "accuracy"), "n_seeds"] == 2
    # A4_s42 is reachable from both groups: its quantization.json is analysed once
    dep = pd.read_csv(out / "deployment_tests.csv")
    assert len(dep) == 1 and dep["group_b"].iloc[0] == "A4[amp]"


def _runs(labels_seeds, n_per_class=20, seed_noise=0.0):
    from src.evaluation import analysis as A
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), n_per_class)
    rows = []
    for label, skill, seeds in labels_seeds:
        for s in seeds:
            logits = rng.normal(0, 1, (len(y), 5))
            logits[np.arange(len(y)), y] += skill + seed_noise * rng.normal()
            p = np.exp(logits); p /= p.sum(1, keepdims=True)
            rows.append(pd.DataFrame({"image_id": [f"i{i:04d}" for i in range(len(y))],
                                      "patient_id": [f"p{i}" for i in range(len(y))], "grade": y,
                                      "pred": p.argmax(1), **{f"prob_{k}": p[:, k] for k in range(5)},
                                      "label": label, "seed": s}))
    return A.split_runs(pd.concat(rows, ignore_index=True))


def test_seed_aggregate_single_seed_equals_paired_bootstrap():
    from src.evaluation import analysis as A
    from src.evaluation.statistical_tests import PatientBootstrap, paired_bootstrap
    runs = _runs([("A", 1.5, [1]), ("B", 1.0, [1])])
    ra, rb = runs[("A", 1)], runs[("B", 1)]
    design = PatientBootstrap(ra.y, ra.patients, 300, 7)
    sa = A.SeedAggregate(runs, design)
    t = {r.endpoint: r for r in sa.compare("A", "B", "f", None)}
    ref = paired_bootstrap(A.metric_fn(ra), A.metric_fn(rb), design)
    for e in ("accuracy", "qwk", "auc_macro"):
        assert t[e].difference == pytest.approx(ref[e]["difference"])
        assert t[e].ci_low == pytest.approx(ref[e]["ci_low"])
        assert t[e].p_value == pytest.approx(ref[e]["p_value"])


def test_seed_aggregate_ci_includes_seed_variance():
    from src.evaluation import analysis as A
    from src.evaluation.statistical_tests import PatientBootstrap
    calm = _runs([("A", 1.5, [1, 2, 3, 4, 5]), ("B", 1.5, [1, 2, 3])], seed_noise=0.0)
    wild = _runs([("A", 1.5, [1, 2, 3, 4, 5]), ("B", 1.5, [1, 2, 3])], seed_noise=1.5)
    def width(runs):
        r = next(iter(runs.values()))
        sa = A.SeedAggregate(runs, PatientBootstrap(r.y, r.patients, 400, 3))
        t = {x.endpoint: x for x in sa.compare("A", "B", "f", None)}["accuracy"]
        return t.ci_high - t.ci_low
    assert width(wild) > width(calm)


def test_seed_aggregate_requires_same_images():
    from src.evaluation import analysis as A
    from src.evaluation.statistical_tests import PatientBootstrap
    runs = _runs([("A", 1.5, [1]), ("B", 1.0, [1])])
    rb = runs[("B", 1)]
    runs[("B", 1)] = A.Run("B", 1, rb.df.iloc[:-1].reset_index(drop=True))
    r = runs[("A", 1)]
    with pytest.raises(ValueError):
        A.SeedAggregate(runs, PatientBootstrap(r.y, r.patients, 50, 1))
