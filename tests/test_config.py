"""Config precedence (audit B1) and flag consistency (audit M7)."""
import warnings

import pytest
import yaml
from omegaconf import OmegaConf

from src.training.config import check_overrides_applied, compose, compose_config
from src.training.engine import validate_cfg

BEST = {"params": {"train.lr": 1.3e-05, "train.weight_decay": 0.0029, "model.alpha0": 0.58,
                   "model.gamma0": 0.76, "loss.lambda_att": 0.0201, "model.dropout": 0.588},
        "objective": "val_ce", "value": 1.61}


@pytest.fixture()
def best_file(tmp_path):
    p = tmp_path / "best_params.yaml"
    p.write_text(yaml.safe_dump(BEST), encoding="utf-8")
    return p.as_posix()


def test_hparams_file_applied(best_file):
    cfg = compose_config([f"hparams_file={best_file}"])
    assert cfg.loss.lambda_att == pytest.approx(0.0201)
    assert cfg.train.lr == pytest.approx(1.3e-05)
    assert cfg.model.dropout == pytest.approx(0.588)


def test_cli_override_beats_hparams_file(best_file):
    ov = ["model=csanet_medical", "loss.lambda_att=0.3", f"hparams_file={best_file}", "seed=43"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cfg = compose_config(ov)
    assert cfg.loss.lambda_att == pytest.approx(0.3)          # requested == effective
    assert cfg.train.lr == pytest.approx(1.3e-05)             # other BO values still applied
    assert list(cfg.hparams_overridden_by_cli) == ["loss.lambda_att"]
    assert check_overrides_applied(cfg, ov) == []
    # and in the YAML that would be written as config_resolved.yaml
    resolved = OmegaConf.create(OmegaConf.to_yaml(cfg, resolve=True))
    assert resolved.loss.lambda_att == pytest.approx(0.3)


def test_lambda_sweep_jobs_keep_their_lambda(best_file):
    from run_ablation import build_jobs
    for exp_id, ov in build_jobs([42], only=["A4"], lambdas=[0.0, 0.12, 0.3, 0.5]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cfg = compose_config([f"exp_id={exp_id}", *ov, f"hparams_file={best_file}"])
        lam = [float(o.split("=")[1]) for o in ov if o.startswith("loss.lambda_att=")]
        if lam:
            assert cfg.loss.lambda_att == pytest.approx(lam[0]), exp_id
        else:
            assert cfg.loss.lambda_att == pytest.approx(0.0201), exp_id


def test_check_overrides_detects_mismatch():
    cfg = compose(["loss.lambda_att=0.2"])
    assert check_overrides_applied(cfg, ["loss.lambda_att=0.3"])
    assert not check_overrides_applied(cfg, ["loss.lambda_att=0.2", "data.image_size=[512,736]"])


@pytest.mark.parametrize("group", ["efficientnet_b3_plain", "drfnet_baseline"])
def test_models_without_attention_disable_prior_mechanisms(group):
    cfg = compose([f"model={group}"])
    assert cfg.loss.use_alignment_loss  # default config value
    with pytest.warns(UserWarning):
        cfg = validate_cfg(cfg)
    assert not cfg.loss.use_alignment_loss and not cfg.model.use_prior_injection


def test_attention_models_keep_flags():
    cfg = validate_cfg(compose(["model=csanet_medical"]))
    assert cfg.loss.use_alignment_loss and cfg.model.use_prior_injection
