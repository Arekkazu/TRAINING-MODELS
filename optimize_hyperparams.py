#!/usr/bin/env python
"""Bayesian hyper-parameter search (Optuna TPE + MedianPruner).

One search per architecture with an IDENTICAL budget (optuna.* in
config/config.yaml: trials, epochs per trial, TPE seed, MedianPruner). Search
space: config/search_space.yaml restricted to the hyper-parameters that exist in
the model (eta, beta, p_drop always; alpha0 with attention; gamma0 with prior
injection; lambda_att with the alignment loss). Objective: best validation CE
(train.monitor) of a short trial. Trials run the same engine as scripts/train.py,
at bo.image_size (512x736) with bo.batch_size and the norm stats bo.norm_stats;
the effective batch (train.effective_batch_size) is the same as in the final runs.

    python optimize_hyperparams.py                              # CSANetMedical (proposed)
    python optimize_hyperparams.py --model agcnn_medical        # a baseline, same budget
    python optimize_hyperparams.py --model drfnet_baseline optuna.n_trials=2 ...

--prior-mode same|off sets the baselines' mechanism flags exactly as
run_baselines.py does (default same). Outputs in results/bo_<ModelName>/:
study.db (SQLite, resumable), trials.csv, best_params_<ModelName>.yaml (usable as
``hparams_file=``; consumed by run_ablation.py / run_baselines.py),
config_resolved.yaml and one sub-folder per trial with its train_log.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

import optuna  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import _bootstrap  # noqa: E402
from src.training.engine import git_commit, run_training, validate_cfg  # noqa: E402
from src.training.protocol import MODELS, PROPOSED, active_space, baseline_overrides, bo_dir  # noqa: E402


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


def make_base(model: str, prior_mode: str = "same", overrides=()):
    """Config of the search for one architecture (flags as run_baselines.py, bo.* resolution)."""
    flags = [] if model == PROPOSED else baseline_overrides(model, prior_mode)
    clash = [o for o in overrides if o.split("=", 1)[0].lstrip("+") in
             ("data.image_size", "train.batch_size", "paths.norm_stats")]
    if clash:
        raise SystemExit(f"{clash}: the search uses bo.image_size / bo.batch_size / bo.norm_stats; "
                         f"override those instead")
    base = validate_cfg(_bootstrap.compose([f"model={model}", *flags, *overrides]))
    if base.get("hparams_file"):
        raise SystemExit("hparams_file is not allowed in the Bayesian search")
    # author decision: the search runs at bo.image_size (final runs at data.image_size)
    base.data.image_size = list(base.bo.image_size)
    base.train.batch_size = int(base.bo.batch_size)
    base.paths.norm_stats = str(base.bo.norm_stats)
    dataset = str(base.get("dataset_name", "eyepacs"))
    if dataset != "eyepacs":  # never resume / overwrite the EyePACS study
        base.optuna.out_dir = bo_dir(str(base.model.name), str(base.paths.results_dir), dataset)
        base.optuna.study_name = f"{dataset}_bo_{base.model.name}"
    return validate_cfg(base)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=PROPOSED, choices=list(MODELS), help="config group")
    ap.add_argument("--prior-mode", default="same", choices=["same", "off"])
    args, overrides = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    base = make_base(args.model, args.prior_mode, overrides)
    oc = base.optuna
    out_dir = ROOT / oc.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    space = active_space(load_space(ROOT / "config" / "search_space.yaml"), base)
    print(f"[bo] model={base.model.name} searching {list(space)}")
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
           "pruner": "MedianPruner", "n_trials_budget": int(oc.n_trials), "model": str(base.model.name),
           "searched": list(space), "use_attention": bool(base.model.use_attention),
           "use_prior_injection": bool(base.model.use_prior_injection),
           "use_alignment_loss": bool(base.loss.use_alignment_loss)}
    best_path = out_dir / f"best_params_{base.model.name}.yaml"
    with open(best_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print(yaml.safe_dump(out, sort_keys=False))
    print(f"train with: python scripts/train.py model={args.model} hparams_file={best_path.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
