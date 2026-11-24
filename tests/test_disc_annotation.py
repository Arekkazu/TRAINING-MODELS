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
    assert summary["heuristic"]["accuracy"] == pytest.approx(0.6)
    assert summary["n_not_visible"] == 1
    rec = summary["recommendation"]
    assert rec["low_confidence"] == "laterality" and rec["hybrid_accuracy_eyepacs"] == pytest.approx(1.0)
    assert 0.05 < rec["low_confidence_threshold"] <= 0.5
