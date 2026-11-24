"""Stratified sample, resumable store and validation of the disc-side heuristic."""
import numpy as np
import pandas as pd
import pytest

from src.data.disc_annotation import AnnotationStore, stratified_sample, wilson_ci


def _pool(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"image_id": [f"i{k}" for k in range(n)],
                         "source": rng.choice(["eyepacs", "aptos"], n, p=[0.8, 0.2]),
                         "grade": rng.integers(0, 5, n), "eye": rng.choice(["left", "right"], n),
                         "disc_side_heuristic": rng.choice(["left", "right"], n),
                         "disc_confidence": rng.uniform(0, 1, n), "rel_path": "x"})


def test_sample_is_stratified_reproducible_and_large_enough():
    pool = _pool()
    s1, s2 = stratified_sample(pool, 200, 42), stratified_sample(pool, 200, 42)
    assert len(s1) >= 200 and s1["image_id"].is_unique
    assert list(s1["image_id"]) == list(s2["image_id"])
    strata = pool.assign(b=pd.cut(pool.disc_confidence, [0, .1, .3, .6, .95, 1.01], right=False)) \
        .groupby(["source", "grade", "b"], observed=True).ngroups
    assert s1.groupby(["source", "grade", "conf_bin"]).ngroups == strata  # every stratum present


def test_store_add_undo_resume(tmp_path):
    pool = _pool(10)
    st = AnnotationStore(tmp_path / "a.csv", "me")
    st.add(pool.iloc[0], "left")
    st.add(pool.iloc[1], "not_visible")
    assert st.undo() == "i1"
    st2 = AnnotationStore(tmp_path / "a.csv", "me")  # resume from disk
    assert st2.done() == {"i0"}
    with pytest.raises(ValueError):
        st2.add(pool.iloc[2], "maybe")


def test_wilson():
    lo, hi = wilson_ci(90, 100)
    assert lo == pytest.approx(0.8256, abs=1e-3) and hi == pytest.approx(0.9448, abs=1e-3)


def test_validation_recommends_laterality_when_it_is_better():
    from validate_disc_heuristic import analyse
    rows = []
    for k in range(100):  # low confidence: heuristic wrong, laterality right
        conf = 0.05 if k < 40 else 0.8
        truth = "left" if k % 2 else "right"
        heur = truth if conf > 0.5 else ("right" if truth == "left" else "left")
        rows.append({"image_id": f"i{k}", "source": "eyepacs", "grade": 0, "eye": truth,
                     "disc_side_heuristic": heur, "disc_confidence": conf, "annotation": truth})
    rows.append({"image_id": "nv", "source": "eyepacs", "grade": 0, "eye": "left",
                 "disc_side_heuristic": "left", "disc_confidence": 0.5, "annotation": "not_visible"})
    summary, by_bin, thresholds, confusion = analyse(pd.DataFrame(rows))
    assert summary["heuristic_unweighted_sample"]["accuracy"] == pytest.approx(0.6)
    assert summary["n_not_visible"] == 1
    rec = summary["recommendation"]
    assert rec["low_confidence"] == "laterality" and rec["hybrid_accuracy_eyepacs"] == pytest.approx(1.0)
    assert 0.05 < rec["low_confidence_threshold"] <= 0.5


def test_weighted_accuracy_reweights_to_the_pool():
    from src.data.disc_annotation import weighted_accuracy
    # pool: 900 high-accuracy images in bin [0.3,0.6), 100 in [0.95,1]
    pool = pd.DataFrame({"image_id": [f"p{i}" for i in range(1000)], "source": "eyepacs", "grade": 0,
                         "disc_confidence": [0.4] * 900 + [0.99] * 100})
    # sample: 10 from each bin; bin A all correct, bin B 2/10 correct
    vis = pd.DataFrame({"image_id": [f"p{i}" for i in range(10)] + [f"p{900 + i}" for i in range(10)],
                        "source": "eyepacs", "grade": 0,
                        "disc_confidence": [0.4] * 10 + [0.99] * 10,
                        "heur_ok": [True] * 10 + [True] * 2 + [False] * 8})
    w = weighted_accuracy(vis, pool, n_boot=200)
    assert w["accuracy_weighted"] == pytest.approx(0.9 * 1.0 + 0.1 * 0.2)   # 0.92, not the raw 0.6
    assert w["coverage"] == pytest.approx(1.0)
    assert w["ci95_low"] <= 0.92 <= w["ci95_high"]


def test_blind_title_reveals_nothing():
    from annotate_disc_side import title_text
    t = title_text(3, 240)
    assert t.startswith("3/240")
    for leak in ("left_", "_left", "_right", "ap_", "eyepacs", "aptos", "heur", "conf"):
        assert leak not in t


def test_sample_excludes_previous_session():
    pool = _pool()
    excl = set(pool["image_id"][:300])
    s = stratified_sample(pool, 100, 43, exclude_ids=excl)
    assert not set(s["image_id"]) & excl


def test_store_records_blind_protocol(tmp_path):
    st = AnnotationStore(tmp_path / "a.csv", "me")
    st.add(_pool(3).iloc[0], "right")
    assert (pd.read_csv(tmp_path / "a.csv")["protocol"] == "blind_v2").all()
