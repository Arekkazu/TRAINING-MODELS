"""Config composition with a well-defined precedence.

    config/config.yaml (+ model group)  <  hparams_file (best_params.yaml)  <  CLI overrides

i.e. explicit command-line overrides always win over the values of the
Bayesian-search file (e.g. ``hparams_file=... loss.lambda_att=0.3`` trains with
lambda 0.3). Implemented by composing twice: once to find ``hparams_file``, then
with the file's entries injected as overrides *before* the user's overrides,
skipping keys the user set explicitly.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import yaml
from omegaconf import DictConfig, OmegaConf

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"


def compose(overrides: Iterable[str] | None = None, config_name: str = "config") -> DictConfig:
    from hydra import compose as _compose
    from hydra import initialize_config_dir
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        cfg = _compose(config_name=config_name, overrides=list(overrides or []))
    OmegaConf.set_struct(cfg, False)
    return cfg


def override_key(ov: str) -> str:
    """'loss.lambda_att=0.3' -> 'loss.lambda_att'; '+x=1' / '~x' / '++x=1' -> 'x'."""
    return ov.split("=", 1)[0].lstrip("+~").strip()


def load_hparams(path: str | Path) -> dict:
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    with open(p, "r", encoding="utf-8") as f:
        hp = yaml.safe_load(f) or {}
    return dict(hp.get("params", hp))


def compose_config(overrides: Iterable[str] | None = None, config_name: str = "config") -> DictConfig:
    overrides = list(overrides or [])
    cfg = compose(overrides, config_name)
    if not cfg.get("hparams_file"):
        return cfg
    user_keys = {override_key(o) for o in overrides}
    hp = load_hparams(cfg.hparams_file)
    injected, kept_cli = [], []
    for k, v in hp.items():
        if k in user_keys:
            kept_cli.append(k)
            continue
        injected.append(f"{k}={yaml.safe_dump(v, default_flow_style=True).strip().splitlines()[0]}")
    cfg = compose(injected + overrides, config_name)
    cfg.hparams_applied = {k: v for k, v in hp.items() if k not in kept_cli}
    cfg.hparams_overridden_by_cli = kept_cli
    if kept_cli:
        warnings.warn(f"hparams_file values overridden by explicit CLI overrides: {kept_cli}")
    return cfg


def _parse_scalar(text: str):
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def check_overrides_applied(cfg: DictConfig, overrides: Iterable[str]) -> list[str]:
    """Return the simple ``key=value`` overrides whose value differs in ``cfg``."""
    bad = []
    for ov in overrides:
        if "=" not in ov or ov.startswith(("~", "hydra")):
            continue
        key, val = ov.split("=", 1)
        key = key.lstrip("+")
        if "." not in key and key in ("model", "dataset"):  # config-group selection
            continue
        want = _parse_scalar(val)
        if isinstance(want, (dict,)):
            continue
        got = OmegaConf.select(cfg, key, default="<missing>")
        if OmegaConf.is_config(got):
            got = OmegaConf.to_container(got, resolve=True)
        if isinstance(want, float) or isinstance(got, float):
            try:
                if abs(float(want) - float(got)) <= 1e-12 * max(1.0, abs(float(want))):
                    continue
            except (TypeError, ValueError):
                pass
        elif want == got or str(want) == str(got):
            continue
        bad.append(f"{key}: requested {want!r}, effective {got!r}")
    return bad
