# DR grading with an anatomical attention prior (EfficientNet-B3)

Code for five-grade diabetic-retinopathy classification with an anatomical
prior injected into attention modules on EfficientNet-B3 (`CSANetMedical`), the
baselines and the ablations used in the revised manuscript. Every number in the
paper must come from `results/<exp_id>/predictions_*.csv` produced by this code.

## Layout
```
config/config.yaml          single source of truth (data, prior, loss, training, BO)
config/model/*.yaml         one file per architecture (flags, attention blocks)
config/search_space.yaml    6-parameter Bayesian search space
split_dataset.py            patient-grouped split -> data/manifest.csv (versioned)
optimize_hyperparams.py     Optuna TPE + MedianPruner -> study.db, best_params.yaml
scripts/                    train, evaluate, ablation, baselines, Grad-CAM, failure
                            cases, quantization benchmark, complexity, smoke test,
                            analyze_results (statistics, see src/evaluation)
src/anatomical_maps/        prior P (anatomical / mirrored / centered_gaussian / uniform)
src/data/                   manifest dataset, FOV crop, train-only augmentation
src/models/                 attention module, architectures, factory
src/training/               loss, training engine
tests/                      pytest suite
```

## Workflow
```bash
python split_dataset.py                      # data/manifest.csv (+ data/split_summary.csv)
python scripts/prepare_dataset.py            # optional FOV-crop/resize cache
python scripts/fetch_weights.py              # ImageNet weights into $TORCH_HOME (once; --check offline)
python scripts/compute_norm_stats.py --out results/norm_stats_check.json --compare data/norm_stats.json
                                             # data/norm_stats.json (train only) is versioned, never overwritten
python optimize_hyperparams.py               # results/bo_CSANetMedical/best_params.yaml
python scripts/train.py hparams_file=results/bo_CSANetMedical/best_params.yaml exp_id=A4_s42
python scripts/run_ablation.py --seeds 42 43 44 -- hparams_file=results/bo_CSANetMedical/best_params.yaml
python scripts/run_baselines.py --seeds 42 43 44
python scripts/gradcam.py --exp-dir results/A4_s42
python scripts/failure_cases.py --exp-dir results/A4_s42
python scripts/quantize_benchmark.py --exp-dir results/A4_s42
python scripts/model_complexity.py
python scripts/analyze_results.py --help     # tables from saved predictions
python -m pytest tests && python scripts/smoke_test.py
```

Config precedence: `config/config.yaml` < `hparams_file` (best_params.yaml) < explicit
command-line overrides; each runner run is verified against its `config_resolved.yaml`.
Models without attention modules (EfficientNetB3Plain, DRFNetBaseline) switch the
alignment loss and prior injection off automatically (with a warning).
Running on the lab PC: see README_LAB.md.

Mechanisms are separable from the command line: `model.use_attention`,
`model.use_prior_injection`, `loss.use_alignment_loss`, `loss.lambda_att`,
`model.prior_type`.

The dataset (`dataset/fused_dataset/{0..4}/`) is not versioned.
