import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.interpretability.localization import (downsample_mask, localization_metrics, mask_centroid,
                                                pearson_in, pixel_auroc)


def test_pixel_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.random(5000) < 0.05
    s = np.round(rng.random(5000) + 0.3 * y, 2)  # many ties
    assert pixel_auroc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_downsample_keeps_single_pixel_lesions():
    m = np.zeros((2848, 4288), np.uint8)
    m[1000, 2000] = 76  # one microaneurysm pixel
    out = downsample_mask(m, (0, 0, 4288, 2848), (708, 1024))
    assert out.shape == (708, 1024) and out.sum() >= 1
    ys, xs = np.nonzero(out)
    assert abs(xs.mean() - 2000 * 1024 / 4288) < 2 and abs(ys.mean() - 1000 * 708 / 2848) < 2


def test_downsample_uses_crop_box():
    m = np.zeros((100, 200), np.uint8)
    m[10:20, 50:60] = 1
    out = downsample_mask(m, (50, 10, 150, 90), (80, 100))  # crop starts at the lesion corner
    ys, xs = np.nonzero(out)
    assert xs.min() == 0 and ys.min() == 0


def test_metrics_perfect_chance_and_uniform():
    h, w = 64, 64
    region = np.ones((h, w), bool)
    mask = np.zeros((h, w), bool)
    mask[20:30, 20:30] = True
    perfect = mask.astype(float)
    r = localization_metrics(perfect, mask, region, tol_px=1)
    assert r["auroc"] == pytest.approx(1.0)
    assert r["energy"] == pytest.approx(1 / mask.mean())
    assert r["pointing"] == pytest.approx(1.0)
    u = localization_metrics(np.ones((h, w)), mask, region, tol_px=0)
    assert u["auroc"] == pytest.approx(0.5)
    assert u["energy"] == pytest.approx(1.0)
    assert u["pointing"] == pytest.approx(mask.mean())   # tied maxima: area share
    inv = localization_metrics(1 - perfect, mask, region)
    assert inv["auroc"] == pytest.approx(0.0)


def test_metrics_respect_region_and_empty_mask():
    h, w = 32, 32
    mask = np.zeros((h, w), bool)
    region = np.zeros((h, w), bool)
    region[:, :16] = True
    mask[:, 20:] = True  # lesion outside the region only
    r = localization_metrics(np.random.default_rng(1).random((h, w)), mask, region)
    assert np.isnan(r["auroc"]) and np.isnan(r["energy"])


def test_centroid_and_pearson():
    m = np.zeros((10, 10), bool)
    m[2:4, 6:8] = True
    assert mask_centroid(m) == (6.5, 2.5)
    a = np.arange(100.0).reshape(10, 10)
    assert pearson_in(a, 2 * a + 1, np.ones((10, 10), bool)) == pytest.approx(1.0)
    assert np.isnan(pearson_in(a, np.ones((10, 10)), np.ones((10, 10), bool)))


def test_iou_top10_exact_with_zero_heavy_map():
    # Grad-CAM after ReLU: >90 % zeros; a perfect map must not select the whole region
    h, w = 100, 100
    region = np.ones((h, w), bool)
    mask = np.zeros((h, w), bool)
    mask[:10, :] = True  # 10 % of the region
    r = localization_metrics(mask.astype(float), mask, region)
    assert r["iou10"] == pytest.approx(1.0)
    half = np.zeros((h, w), bool)
    half[:5, :] = True
    # 500 ones + 500 tied zeros drawn at random from 9500 (≈26 on the mask): IoU ≈ 526/1474
    assert 0.33 < localization_metrics(half.astype(float), mask, region)["iou10"] < 0.39


def test_normalize_in_uses_region_only():
    from src.interpretability.localization import normalize_in
    x = np.array([[0.0, 5.0], [10.0, 100.0]])
    region = np.array([[True, True], [True, False]])
    out = normalize_in(x, region)
    assert out[0, 0] == 0 and out[1, 0] == 1 and out[1, 1] == 1  # outside value clipped


def test_read_mask_ignores_alpha(tmp_path):
    import cv2
    import sys
    sys.path.insert(0, "scripts")
    from localization_idrid import read_mask
    rgba = np.zeros((20, 30, 4), np.uint8)
    rgba[..., 3] = 255          # opaque alpha everywhere (IDRiD_81_EX.tif)
    rgba[5:8, 10:12, 2] = 255   # the lesion
    p = tmp_path / "m.tif"
    ok, buf = cv2.imencode(".tif", rgba)
    buf.tofile(str(p))
    m = read_mask(p)
    assert m.shape == (20, 30) and m.sum() == 6
    grey = np.zeros((20, 30), np.uint8)
    grey[1, 1] = 76
    cv2.imencode(".tif", grey)[1].tofile(str(tmp_path / "g.tif"))
    assert read_mask(tmp_path / "g.tif").sum() == 1
    assert read_mask(tmp_path / "missing.tif") is None


def test_limit_refused_in_default_output():
    import sys
    sys.path.insert(0, "scripts")
    import localization_idrid as L
    with pytest.raises(SystemExit):
        L._run(["results/x_s42"], "data/local/idrid", None, L.DEFAULT_OUT, limit=3)
