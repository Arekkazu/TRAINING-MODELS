#!/usr/bin/env python
"""Single entry point for training (Hydra config + Hydra override syntax).

Examples
    python scripts/train.py                                   # CSANetMedical, seed 42
    python scripts/train.py model=efficientnet_b3_plain seed=43     # no attention: alignment
                                                              # loss / injection auto-disabled
    python scripts/train.py hparams_file=results/bo_CSANetMedical/best_params.yaml
    python scripts/train.py hparams_file=... loss.lambda_att=0.3   # CLI beats hparams_file
    python scripts/train.py model.use_prior_injection=false loss.lambda_att=0 exp_id=A1_s42
    python scripts/train.py --config-name config ...          # alternative top-level config

Writes results/<exp_id>/ (config_resolved.yaml, git_commit.txt, env.txt,
train.log, train_log.csv, best.ckpt, predictions_{val,test}.csv, summary.yaml).

The config is composed with Hydra's compose API rather than ``@hydra.main``:
hydra-core 1.3.x's CLI parser is incompatible with Python 3.14's argparse
("badly formed help string"); the override grammar is identical.
"""
import sys

import _bootstrap  # noqa: F401

from src.training.config import check_overrides_applied
from src.training.engine import run_training, validate_cfg


def parse(argv):
    config_name, overrides, it = "config", [], iter(argv)
    for a in it:
        if a in ("--config-name", "-cn"):
            config_name = next(it)
        elif a.startswith("--config-name="):
            config_name = a.split("=", 1)[1]
        elif a in ("-h", "--help"):
            print(__doc__)
            sys.exit(0)
        else:
            overrides.append(a)
    return config_name, overrides


def main(argv=None):
    config_name, overrides = parse(sys.argv[1:] if argv is None else argv)
    cfg = validate_cfg(_bootstrap.compose_config(overrides, config_name))
    mech = {"loss.use_alignment_loss", "model.use_prior_injection"}
    bad = [b for b in check_overrides_applied(cfg, overrides)
           if not (b.split(":")[0] in mech and not cfg.model.use_attention)]
    if bad:
        sys.exit(f"overrides not applied: {bad}")
    run_training(cfg)


if __name__ == "__main__":
    main()
