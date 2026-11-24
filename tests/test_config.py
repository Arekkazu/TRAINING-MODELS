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
    assert not check_overrides_applied(cfg, ["loss.lambda_att=0.2", "data.image_size=[708,1024]"])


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


@pytest.mark.parametrize("group,expected", [
    ("csanet_medical", {"train.lr", "train.weight_decay", "model.dropout", "model.alpha0", "model.gamma0",
                        "loss.lambda_att"}),
    ("agcnn_medical", {"train.lr", "train.weight_decay", "model.dropout", "model.alpha0", "model.gamma0",
                       "loss.lambda_att"}),
    ("efficientnet_b3_plain", {"train.lr", "train.weight_decay", "model.dropout"}),
    ("drfnet_baseline", {"train.lr", "train.weight_decay", "model.dropout"}),
])
def test_bo_space_and_resolution_per_model(group, expected):
    from optimize_hyperparams import load_space, make_base
    from src.training.config import ROOT
    from src.training.protocol import active_space
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = make_base(group)
    space = active_space(load_space(ROOT / "config" / "search_space.yaml"), base)
    assert set(space) == expected
    assert list(base.data.image_size) == list(base.bo.image_size) == [512, 736]
    assert base.paths.norm_stats == base.bo.norm_stats


def test_final_resolution_and_effective_batch():
    from src.training.engine import accumulation_steps
    cfg = compose([])
    assert list(cfg.data.image_size) == [708, 1024]
    assert accumulation_steps(cfg) * cfg.train.batch_size == cfg.train.effective_batch_size == 16
    assert accumulation_steps(compose(["train.batch_size=2"])) == 8
    with pytest.raises(ValueError):
        accumulation_steps(compose(["train.batch_size=3"]))


def test_baselines_require_their_own_bo(tmp_path):
    from run_baselines import build_jobs
    hp = tmp_path / "results" / "bo_AGCNNMedical" / "best_params_AGCNNMedical.yaml"
    hp.parent.mkdir(parents=True)
    hp.write_text("params: {train.lr: 0.001}")
    # MARRNet has no BO result: skipped (and reported), AGCNN still runs
    jobs, skipped = build_jobs([42], ["agcnn_medical", "marrnet_medical"], root=tmp_path)
    assert [j[0] for j in jobs] == ["AGCNNMedical_s42"]
    assert skipped == ["results/bo_MARRNetMedical/best_params_MARRNetMedical.yaml"]
    jobs, skipped = build_jobs([42], ["marrnet_medical"], root=tmp_path, allow_missing_bo=True)
    assert jobs[0][0] == "MARRNetMedical_nobo_s42" and skipped == []
    (exp_id, ov), = build_jobs([42], ["agcnn_medical"], dataset="fused", root=tmp_path)[0]
    assert exp_id == "fused_AGCNNMedical_s42"
    assert "hparams_file=results/bo_AGCNNMedical/best_params_AGCNNMedical.yaml" in ov
    assert "dataset=fused" in ov and "loss.use_alignment_loss=true" in ov
