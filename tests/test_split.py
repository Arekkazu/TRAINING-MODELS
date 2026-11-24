"""Integrity of the versioned split manifest (data/manifest.csv)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.csv"
needs_manifest = pytest.mark.skipif(not MANIFEST.exists(), reason="data/manifest.csv not generated")


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(MANIFEST, dtype={"image_id": str, "patient_id": str})


@needs_manifest
def test_columns(df):
    for c in ["image_id", "rel_path", "source", "patient_id", "eye", "grade", "split", "sha1", "disc_side"]:
        assert c in df.columns


@needs_manifest
def test_no_patient_shared_between_splits(df):
    s = df.groupby("patient_id")["split"].nunique()
    assert (s == 1).all(), s[s > 1].index.tolist()[:10]


@needs_manifest
def test_no_offline_augmented_copies(df):
    assert not df["image_id"].str.contains("_aug", case=False).any()
    assert not df["rel_path"].str.contains("_aug", case=False).any()


@needs_manifest
def test_counts(df):
    assert len(df) == 5 * 708
    assert (df.groupby("grade").size() == 708).all()
    frac = df["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.02
    assert abs(frac["val"] - 0.15) < 0.02 and abs(frac["test"] - 0.15) < 0.02
    g = pd.crosstab(df["grade"], df["split"], normalize="index")  # ~stratified per grade
    assert ((g["train"] - 0.70).abs() < 0.03).all()


@needs_manifest
def test_unique_images_and_hashes(df):
    assert df["image_id"].is_unique
    assert df["sha1"].is_unique
    assert df["sha1"].str.fullmatch(r"[0-9a-f]{40}").all()


@needs_manifest
def test_value_domains(df):
    assert set(df["split"]) == {"train", "val", "test"}
    assert set(df["source"]) <= {"eyepacs", "aptos"}
    assert set(df["eye"]) <= {"left", "right", "unknown"}
    assert set(df["disc_side"]) <= {"left", "right"}
    ep = df[df["source"] == "eyepacs"]
    assert (ep["patient_id"] == "eyepacs_" + ep["image_id"].str.split("_").str[0]).all()
    assert (df.loc[df["source"] == "aptos", "eye"] == "unknown").all()


def test_assign_splits_never_shares_groups():
    from split_dataset import assign_splits
    rng = np.random.default_rng(0)
    n = 600
    toy = pd.DataFrame({"patient_id": [f"p{i // 2}" for i in range(n)], "grade": rng.integers(0, 5, n)})
    s = assign_splits(toy, seed=42)
    assert (toy.assign(s=s).groupby("patient_id")["s"].nunique() == 1).all()
    assert set(s) == {"train", "val", "test"}
