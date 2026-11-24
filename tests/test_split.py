"""Integrity of the versioned split manifests: data/manifest.csv (main, EyePACS only)
and data/manifest_fused.csv (EyePACS + APTOS, sensitivity analysis)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = {"eyepacs": ROOT / "data" / "manifest.csv", "fused": ROOT / "data" / "manifest_fused.csv"}
needs_manifest = pytest.mark.skipif(not all(p.exists() for p in MANIFESTS.values()),
                                    reason="manifests not generated")


@pytest.fixture(scope="module", params=list(MANIFESTS))
def df(request):
    d = pd.read_csv(MANIFESTS[request.param], dtype={"image_id": str, "patient_id": str})
    d.attrs["name"] = request.param
    return d


@needs_manifest
def test_main_manifest_is_eyepacs_only():
    d = pd.read_csv(MANIFESTS["eyepacs"])
    assert set(d["source"]) == {"eyepacs"}
    f = pd.read_csv(MANIFESTS["fused"])
    assert set(f["source"]) == {"eyepacs", "aptos"}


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


@needs_manifest
def test_fused_manifest_keeps_the_main_split_of_every_patient():
    """Audit v2 N2: the sensitivity manifest must not move main val/test patients into its train."""
    m = pd.read_csv(MANIFESTS["eyepacs"], dtype={"patient_id": str})
    f = pd.read_csv(MANIFESTS["fused"], dtype={"patient_id": str})
    main_split = m.groupby("patient_id")["split"].first()
    shared = f[f["patient_id"].isin(main_split.index)]
    assert (shared["split"].values == shared["patient_id"].map(main_split).values).all()
    held_out = set(m.loc[m["split"] != "train", "sha1"])
    assert not held_out & set(f.loc[f["split"] == "train", "sha1"])
    held_out_p = set(m.loc[m["split"] != "train", "patient_id"])
    assert not held_out_p & set(f.loc[f["split"] == "train", "patient_id"])
    test_p = set(m.loc[m["split"] == "test", "patient_id"])
    assert not test_p & set(f.loc[f["split"] != "test", "patient_id"])
