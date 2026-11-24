#!/usr/bin/env python
"""Bayesian hyper-parameter search (Optuna TPE + MedianPruner).

Search space: config/search_space.yaml (6 hyper-parameters: eta, beta, alpha0,
gamma0, lambda_att, p_drop). Objective: best validation CE (train.monitor) of a
short trial of ``optuna.epochs_per_trial`` epochs. Trials run the same
training engine as scripts/train.py.

    python optimize_hyperparams.py                          # 50 trials, CSANetMedical
    python optimize_hyperparams.py optuna.n_trials=2 optuna.epochs_per_trial=1 ...

Outputs in ``optuna.out_dir`` (default results/bo_<model>/): study.db (SQLite,
resumable), trials.csv, best_params.yaml (usable as ``hparams_file=``),
config_resolved.yaml and one sub-folder per trial with its train_log.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import optuna  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import _bootstrap  # noqa: E402
from src.training.engine import git_commit, run_training  # noqa: E402


def load_space(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def suggest(trial: optuna.Trial, space: dict) -> dict:
    params = {}
    for key, spec in space.items():
        if spec["dist"] == "loguniform":
            params[key] = trial.suggest_float(key, float(spec["low"]), float(spec["high"]), log=True)
        elif spec["dist"] == "uniform":
            params[key] = trial.suggest_float(key, float(spec["low"]), float(spec["high"]))
        else:
            raise ValueError(f"unsupported distribution {spec['dist']} for {key}")
    return params


def main(argv=None):
    overrides = list(sys.argv[1:] if argv is None else argv)
    base = _bootstrap.compose(overrides)
    if base.get("hparams_file"):
        raise SystemExit("hparams_file is not allowed in the Bayesian search")
    oc = base.optuna
    out_dir = ROOT / oc.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    space = load_space(ROOT / "config" / "search_space.yaml")
    (out_dir / "config_resolved.yaml").write_text(OmegaConf.to_yaml(base, resolve=True), encoding="utf-8")
    (out_dir / "search_space.yaml").write_text(yaml.safe_dump(space, sort_keys=False), encoding="utf-8")
    (out_dir / "git_commit.txt").write_text(git_commit() + "\n", encoding="utf-8")

    storage = f"sqlite:///{(out_dir / 'study.db').as_posix()}"
    study = optuna.create_study(
        study_name=str(oc.study_name), storage=storage, load_if_exists=True, direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=int(oc.sampler_seed)),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=int(oc.pruner_startup_trials),
                                           n_warmup_steps=int(oc.pruner_warmup_epochs)))
    monitor = str(base.train.monitor)

    def objective(trial: optuna.Trial) -> float:
        cfg = OmegaConf.create(OmegaConf.to_container(base, resolve=True))
        for k, v in suggest(trial, space).items():
            OmegaConf.update(cfg, k, v, merge=True)
        cfg.train.epochs = int(oc.epochs_per_trial)
        cfg.train.max_train_batches = oc.max_train_batches
        cfg.train.max_val_batches = oc.max_val_batches
        cfg.exp_id = f"{oc.study_name}_trial{trial.number:03d}"
        cfg.overwrite = True  # trial numbers are unique within a study
        summary = run_training(cfg, trial=trial, out_dir=out_dir / "trials" / f"trial_{trial.number:03d}",
                               predict=False)
        return float(summary[f"best_{monitor}"])

    remaining = int(oc.n_trials) - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, gc_after_trial=True, catch=(RuntimeError,))

    study.trials_dataframe().to_csv(out_dir / "trials.csv", index=False, lineterminator="\n")
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not complete:
        print("no completed trials")
        return
    best = study.best_trial
    out = {"params": {k: float(v) for k, v in best.params.items()},
           "objective": monitor, "value": float(best.value), "trial": best.number,
           "n_trials": len(study.trials), "n_complete": len(complete),
           "n_pruned": len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]),
           "epochs_per_trial": int(oc.epochs_per_trial), "sampler": "TPE", "sampler_seed": int(oc.sampler_seed),
           "pruner": "MedianPruner", "model": str(base.model.name)}
    with open(out_dir / "best_params.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print(yaml.safe_dump(out, sort_keys=False))
    print(f"train with: python scripts/train.py hparams_file={(out_dir / 'best_params.yaml').relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
