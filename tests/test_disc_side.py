"""Heuristic v2: robust to a bright FOV rim and uneven illumination (synthetic images)."""
import cv2
import numpy as np
import pytest

from src.data.disc_side import estimate_disc_side_v2


def _fundus(disc_x: int, rim_side: str | None = None, gradient: bool = False) -> np.ndarray:
    img = np.zeros((600, 900, 3), np.uint8)
    cv2.circle(img, (450, 300), 290, (40, 90, 150), -1)
    if gradient:  # illumination brighter on the side opposite the disc
        g = np.linspace(1.6, 0.8, 900)[None, :, None] if disc_x > 450 else np.linspace(0.8, 1.6, 900)[None, :, None]
        img = np.clip(img * g, 0, 255).astype(np.uint8)
    if rim_side:  # bright crescent on the FOV rim (reflex)
        x = 450 - 270 if rim_side == "left" else 450 + 270
        rim = np.zeros_like(img)
        cv2.circle(rim, (x, 300), 40, (230, 230, 230), -1)
        mask = np.zeros(img.shape[:2], np.uint8)
        cv2.circle(mask, (450, 300), 290, 1, -1)
        img = np.where((rim > 0) & (mask[..., None] > 0), rim, img)
    cv2.circle(img, (disc_x, 300), 35, (200, 220, 240), -1)
    return cv2.GaussianBlur(img, (0, 0), 2)


@pytest.mark.parametrize("disc_x,expected", [(640, "right"), (260, "left")])
def test_disc_side_plain(disc_x, expected):
    side, conf = estimate_disc_side_v2(_fundus(disc_x))
    assert side == expected and 0.0 <= conf <= 1.0


@pytest.mark.parametrize("disc_x,expected,rim", [(640, "right", "left"), (260, "left", "right")])
def test_bright_rim_and_gradient_on_the_other_side(disc_x, expected, rim):
    side, _ = estimate_disc_side_v2(_fundus(disc_x, rim_side=rim, gradient=True))
    assert side == expected


def test_mirror_symmetry():
    img = _fundus(640, rim_side="left", gradient=True)
    s1, c1 = estimate_disc_side_v2(img)
    s2, c2 = estimate_disc_side_v2(img[:, ::-1].copy())
    assert {s1, s2} == {"left", "right"} and c1 == pytest.approx(c2, abs=0.05)
