import numpy as np
import pytest

from src.anatomical_maps import PRIOR_TYPES, PriorBank, build_prior, disc_center
from src.data.transforms import AugParams, TrainAugment

H, W = 128, 184  # landscape, like 708 x 1024


@pytest.mark.parametrize("ptype", PRIOR_TYPES)
def test_shape_is_height_by_width_and_range(ptype):
    p = build_prior(ptype, H, W, "right")
    assert p.shape == (H, W)
    assert p.dtype == np.float32
    assert p.min() >= 0.0 and p.max() <= 1.0 + 1e-6


def test_disc_on_the_requested_side():
    for side in ("left", "right"):
        p = build_prior("anatomical", H, W, side)
        # exclude the central (macula) region and compare the disc halves
        left = p[:, : W // 3].max()
        right = p[:, 2 * W // 3:].max()
        assert (right > left) if side == "right" else (left > right)
        cx, cy = disc_center(H, W, side)
        assert abs(cy - (H / 2 - 0.5)) < 1e-6
        assert (cx > W / 2) if side == "right" else (cx < W / 2)


def test_disc_peak_location():
    p = build_prior("anatomical", H, W, "right")
    band = p[:, int(0.6 * W):]  # right of the macula
    y, x = np.unravel_index(np.argmax(band), band.shape)
    x += int(0.6 * W)
    assert abs(x - 0.75 * W) <= 2 and abs(y - H / 2) <= 2


def test_left_is_exact_mirror_of_right():
    r = build_prior("anatomical", H, W, "right")
    l = build_prior("anatomical", H, W, "left")
    np.testing.assert_allclose(l, r[:, ::-1], atol=1e-5)


def test_mirrored_prior_puts_disc_on_wrong_side():
    np.testing.assert_allclose(build_prior("mirrored", H, W, "right"),
                               build_prior("anatomical", H, W, "left"), atol=1e-6)


def test_control_priors_do_not_depend_on_side():
    for t in ("uniform", "centered_gaussian"):
        np.testing.assert_allclose(build_prior(t, H, W, "left"), build_prior(t, H, W, "right"))
    assert np.all(build_prior("uniform", H, W) == 1.0)
    c = build_prior("centered_gaussian", H, W)
    np.testing.assert_allclose(c, c[:, ::-1], atol=1e-6)
    np.testing.assert_allclose(c, c[::-1, :], atol=1e-6)


def test_vessel_pattern_centred_on_disc_not_swapped():
    from src.anatomical_maps.prior_fusion import vascular_pattern
    cx, cy = 140.0, 40.0
    v = vascular_pattern(H, W, cx, cy, num_branches=8, radial_sigma=30.0)
    # ray k=0 points to +x from the disc; between two rays (22.5 deg) it is dark
    r = 20
    a = np.deg2rad(22.5)
    on_ray = v[int(cy), int(cx) + r]
    off_ray = v[int(round(cy + r * np.sin(a))), int(round(cx + r * np.cos(a)))]
    assert on_ray > 5 * off_ray
    # radial decay must be measured from (cx, cy): far corner is ~0
    assert v[int(cy), int(cx) + 5] > 0.5
    assert v[H - 1, 0] < 1e-3


def test_unknown_prior_type_raises():
    with pytest.raises(ValueError):
        build_prior("shuffled", H, W)
    with pytest.raises(ValueError):
        PriorBank("nope", H, W)


def test_augmentation_applies_same_warp_to_image_and_prior():
    rng = np.random.default_rng(0)
    p = build_prior("anatomical", H, W, "right")
    img = np.repeat(p[:, :, None], 3, axis=2)
    aug = TrainAugment(AugParams(brightness_limit=0.0, noise_std_min=0.0, noise_std_max=0.0))
    img2, p2 = aug(img.copy(), p.copy(), rng)
    np.testing.assert_allclose(img2[:, :, 0], p2, atol=1e-5)
    assert not np.allclose(p2, p)  # something actually moved


def test_cache_key_includes_fov_crop():
    from src.data.io import cache_path
    a = cache_path("c", (512, 736), "img", True)
    b = cache_path("c", (512, 736), "img", False)
    assert a != b and a.parent.name == "512x736" and b.parent.name == "512x736_nofov"


def test_low_confidence_resolution():
    from src.anatomical_maps import resolve_prior_key
    assert resolve_prior_key("left", 0.05, "right", "none", 0.1) == "left"
    assert resolve_prior_key("left", 0.50, "right", "centered", 0.1) == "left"
    assert resolve_prior_key("left", 0.05, "right", "centered", 0.1) == "center"
    assert resolve_prior_key("left", 0.05, "right", "laterality", 0.1) == "right"
    assert resolve_prior_key("left", 0.05, "unknown", "laterality", 0.1) == "center"
    with pytest.raises(ValueError):
        resolve_prior_key("left", 0.05, "right", "bogus", 0.1)


def test_center_prior_is_symmetric_macula_only():
    c = build_prior("anatomical", H, W, "center")
    np.testing.assert_allclose(c, c[:, ::-1], atol=1e-6)
    y, x = np.unravel_index(np.argmax(c), c.shape)
    assert abs(x - (W / 2 - 0.5)) <= 1 and abs(y - (H / 2 - 0.5)) <= 1
    np.testing.assert_allclose(build_prior("mirrored", H, W, "center"), c)
    np.testing.assert_allclose(build_prior("uniform", H, W, "center"), 1.0)


def test_dataset_uses_low_confidence_prior(tmp_path):
    import pandas as pd
    from src.data.dataset import RetinaDataset
    from src.data.io import write_png
    rows = []
    for i, (side, conf, eye) in enumerate([("left", 0.9, "right"), ("left", 0.01, "right"),
                                           ("right", 0.01, "unknown")]):
        img = np.zeros((40, 60, 3), np.uint8)
        img[5:35, 10:50] = 120
        write_png(tmp_path / f"im{i}.png", img)
        rows.append(dict(image_id=f"im{i}", rel_path=f"im{i}.png", disc_side=side, disc_confidence=conf,
                         eye=eye, grade=0, patient_id=f"p{i}", source="eyepacs"))
    df = pd.DataFrame(rows)
    ds = RetinaDataset(df, tmp_path, (H, W), low_confidence="laterality", low_confidence_threshold=0.1)
    assert ds.prior_keys == ["left", "right", "center"]
    np.testing.assert_allclose(ds[1]["prior"][0].numpy(), build_prior("anatomical", H, W, "right"))
    ds2 = RetinaDataset(df, tmp_path, (H, W))
    assert ds2.prior_keys == ["left", "left", "right"]


def test_two_threshold_rule():
    from src.anatomical_maps import resolve_prior_key
    kw = dict(mode="laterality", threshold=0.1, high_threshold=0.95)
    assert resolve_prior_key("left", 0.50, "right", **kw) == "left"        # inside [t_low, t_high)
    assert resolve_prior_key("left", 0.05, "right", **kw) == "right"       # below: laterality
    assert resolve_prior_key("left", 0.97, "right", **kw) == "right"       # above: laterality
    assert resolve_prior_key("left", 0.97, "unknown", **kw) == "center"    # APTOS: centered
    assert resolve_prior_key("left", 0.97, "right", "laterality", 0.1, None) == "left"  # no upper limit
