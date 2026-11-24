import pytest
import torch

from src.models.attention.anatomical_attention import AnatomicalAttentionModule
from src.models.factory import build_model, list_models

X = torch.randn(2, 3, 96, 128)
P = torch.rand(2, 1, 96, 128)


@pytest.mark.parametrize("name", list_models())
def test_forward_common_interface(name):
    torch.manual_seed(0)
    m = build_model({"name": name, "pretrained": False, "dropout": 0.3}, 5).eval()
    with torch.no_grad():
        logits, maps = m(X, P)
    assert logits.shape == (2, 5)
    assert isinstance(maps, dict)
    for a in maps.values():
        assert a.dim() == 4 and a.shape[0] == 2
    assert bool(maps) == m.use_attention
    m.get_submodule(m.gradcam_layer)  # Grad-CAM layer exists
    drops = [mod.p for mod in m.modules() if isinstance(mod, torch.nn.Dropout)]
    assert drops == [0.3]  # head dropout comes from the config only


@pytest.mark.parametrize("name", ["CSANetMedical", "AGCNNMedical", "MARRNetMedical", "CAMCLMedical"])
def test_without_prior_injection_prior_is_ignored(name):
    m = build_model({"name": name, "pretrained": False, "use_prior_injection": False,
                     "dropout": 0.0}, 5).train()
    p2 = torch.rand_like(P)
    with torch.no_grad():  # re-seed: stochastic depth is active in train mode
        torch.manual_seed(1)
        a, _ = m(X, P)
        torch.manual_seed(1)
        b, _ = m(X, p2)
        torch.manual_seed(1)
        c, _ = m(X, None)
    assert torch.equal(a, b) and torch.equal(a, c)
    assert a.abs().max() > 1e-4  # non-degenerate output


def test_with_prior_injection_prior_matters_and_is_required():
    # train-mode BN (batch statistics): a randomly initialised EfficientNet in eval
    # mode with default running stats shrinks activations to ~1e-14
    m = build_model({"name": "CSANetMedical", "pretrained": False, "dropout": 0.0}, 5).train()
    with torch.no_grad():
        torch.manual_seed(1)
        a, _ = m(X, P)
        torch.manual_seed(1)
        b, _ = m(X, torch.zeros_like(P))
    assert not torch.allclose(a, b)
    with pytest.raises(ValueError):
        m(X, None)


def test_plain_has_no_attention_and_same_backbone():
    plain = build_model({"name": "EfficientNetB3Plain", "pretrained": False}, 5)
    csa = build_model({"name": "CSANetMedical", "pretrained": False, "attention_blocks": [4, 9, 14]}, 5)
    assert len(plain.attention_modules) == 0
    assert sorted(csa.attention_modules.keys()) == ["14", "4", "9"]
    n_plain = sum(p.numel() for p in plain.parameters())
    n_att = sum(p.numel() for p in csa.attention_modules.parameters())
    assert sum(p.numel() for p in csa.parameters()) == n_plain + n_att


def test_attention_equation():
    torch.manual_seed(0)
    mod = AnatomicalAttentionModule(16, reduction=4, alpha0=0.3, gamma0=0.7).eval()
    f = torch.randn(2, 16, 8, 12)
    p = torch.rand(2, 1, 8, 12)
    with torch.no_grad():
        out, att = mod(f, p)
        a_s = mod.sa(f).mean(1, keepdim=True)
        a_c = mod.ca(f).view(2, 16, 1, 1)
        m = 0.3 * a_s + 0.7 * a_c
        exp_att = 0.7 * (m * p) + 0.3
        assert torch.allclose(att, exp_att, atol=1e-6)
        assert torch.allclose(out, f + mod.residual_conv(f * exp_att), atol=1e-5)
    mod2 = AnatomicalAttentionModule(16, 4, 0.3, 0.7, use_prior_injection=False).eval()
    mod2.load_state_dict(mod.state_dict())
    with torch.no_grad():
        _, att2 = mod2(f, None)
    assert torch.allclose(att2, m, atol=1e-6)


def test_spatial_branch_minimum_channels():
    m = AnatomicalAttentionModule(32, reduction=16)
    assert m.sa[0].out_channels == 8          # max(8, 32 // 16)
    assert m.ca[2].out_features == 2          # channel branch keeps C // r
    assert AnatomicalAttentionModule(256, 16).sa[0].out_channels == 16
    assert AnatomicalAttentionModule(4, 16).sa[0].out_channels == 4  # capped at C


@pytest.mark.parametrize("name", list_models())
def test_forward_at_final_resolution_708x1024(name):
    """708 is not a multiple of 32: every backbone and the attention must accept it unpadded."""
    m = build_model({"name": name, "pretrained": False}, 5).eval()
    x = torch.randn(1, 3, 708, 1024)
    p = torch.rand(1, 1, 708, 1024)
    with torch.no_grad():
        logits, maps = m(x, p)
    assert logits.shape == (1, 5) and torch.isfinite(logits).all()
    for a in maps.values():
        assert a.shape[0] == 1 and a.shape[2] > 0 and a.shape[3] > 0
