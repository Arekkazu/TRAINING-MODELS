import pytest
import torch
import torch.nn.functional as F

from src.training.loss_functions import TotalLoss, alignment_loss, build_loss, soft_dice


def _batch(seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(4, 5, generator=g)
    y = torch.randint(0, 5, (4,), generator=g)
    maps = {"a": torch.rand(4, 8, 16, 24, generator=g), "b": torch.rand(4, 16, 8, 12, generator=g)}
    prior = torch.rand(4, 1, 64, 96, generator=g)
    return logits, y, maps, prior


def test_lambda_zero_equals_ce():
    logits, y, maps, prior = _batch()
    out = TotalLoss(0.1, None, use_alignment_loss=True, lambda_att=0.0)(logits, y, maps, prior)
    ce = F.cross_entropy(logits, y, label_smoothing=0.1)
    assert torch.equal(out["total"], ce)
    assert torch.equal(out["ce"], ce)


def test_flag_off_equals_ce_even_with_lambda():
    logits, y, maps, prior = _batch()
    out = TotalLoss(0.1, None, use_alignment_loss=False, lambda_att=0.5)(logits, y, maps, prior)
    assert torch.equal(out["total"], F.cross_entropy(logits, y, label_smoothing=0.1))
    assert out["att"] > 0  # still logged (detached)


def test_total_is_ce_plus_lambda_att():
    logits, y, maps, prior = _batch()
    lam = 0.3
    out = TotalLoss(0.1, None, True, lam)(logits, y, maps, prior)
    exp = F.cross_entropy(logits, y, label_smoothing=0.1) + lam * alignment_loss(maps, prior)
    assert torch.allclose(out["total"], exp)


def test_alignment_formula():
    _, _, maps, prior = _batch()
    terms = []
    for a in maps.values():
        abar = a.mean(1, keepdim=True)
        p = F.interpolate(prior, size=a.shape[2:], mode="bilinear", align_corners=False)
        d = (2 * (abar * p).flatten(1).sum(1) + 1e-6) / (abar.flatten(1).sum(1) + p.flatten(1).sum(1) + 1e-6)
        terms.append((1 - d).mean())
    assert torch.allclose(alignment_loss(maps, prior), torch.stack(terms).mean())


def test_dice_perfect_and_disjoint():
    a = torch.zeros(1, 1, 4, 4)
    a[..., :2] = 1
    assert torch.allclose(soft_dice(a, a), torch.ones(1))
    assert soft_dice(a, 1 - a).item() < 1e-5


def test_no_class_weights_by_default():
    loss = build_loss({"label_smoothing": 0.1, "class_weights": None,
                       "use_alignment_loss": False, "lambda_att": 0.1})
    assert loss.class_weights is None


def test_class_weights_applied_when_given():
    logits, y, _, _ = _batch()
    w = [1.0, 2.0, 1.5, 1.2, 1.0]
    out = TotalLoss(0.1, w, False, 0.0)(logits, y)
    exp = F.cross_entropy(logits, y, weight=torch.tensor(w), label_smoothing=0.1)
    assert torch.allclose(out["total"], exp)


def test_alignment_requires_maps():
    logits, y, _, prior = _batch()
    with pytest.raises(ValueError):
        TotalLoss(0.1, None, True, 0.1)(logits, y, {}, prior)


def test_alignment_gradient_reaches_maps():
    logits, y, maps, prior = _batch()
    maps = {k: v.requires_grad_(True) for k, v in maps.items()}
    TotalLoss(0.1, None, True, 0.2)(logits, y, maps, prior)["total"].backward()
    assert all(v.grad is not None and v.grad.abs().sum() > 0 for v in maps.values())
