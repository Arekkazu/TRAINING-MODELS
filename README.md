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

## Data and resolution
* Main dataset: **EyePACS only** (`data/manifest.csv`, 708 images per grade, patient-grouped
  70/15/15, seed 42; `python split_dataset.py --sources eyepacs`). Sensitivity analysis:
  EyePACS + APTOS (`data/manifest_fused.csv`, `dataset=fused`, exp_id prefix `fused_`).
* External validation: APTOS 2019 (`scripts/prepare_external.py` -> `data/external_aptos_{main,fused}.csv`,
  `scripts/evaluate.py --external` -> `predictions_external.csv`).
* Final runs at **708x1024** (`data.image_size`); the Bayesian search alone at 512x736
  (`bo.image_size`). Train-only normalisation statistics per manifest and resolution:
  `data/norm_stats[_fused].json` (708x1024) and `data/norm_stats[_fused]_512.json` (512x736);
  they differ by at most 1.9e-4.
* Effective batch 16 for every model (`train.effective_batch_size`); the physical batch
  (`train.batch_size`) is chosen by VRAM and the difference is made up by gradient accumulation.

## Workflow
```bash
python scripts/fetch_weights.py              # ImageNet weights into $TORCH_HOME (once; --check offline)
python scripts/prepare_dataset.py            # optional FOV-crop/resize cache (per resolution)
for m in csanet_medical efficientnet_b3_plain agcnn_medical marrnet_medical camcl_medical drfnet_baseline; do
  python optimize_hyperparams.py --model $m  # results/bo_<Model>/best_params_<Model>.yaml, same budget
done
bash scripts/linux/run_all.sh --tier 1                 # or step by step:
python scripts/run_ablation.py --seeds 42 43 44          # A0-A6 + lambda sweep; A4 = proposed
python scripts/run_baselines.py --seeds 42 43 44         # each with its own best_params_<Model>.yaml
python scripts/run_ablation.py --dataset fused --only A0 A4 --lambdas   # sensitivity analysis
python scripts/prepare_external.py --csv <aptos>/train.csv --images <aptos>/train_images
python scripts/evaluate.py --exp-dir results/A4_s42 --external auto
python scripts/annotate_disc_side.py --annotator <name>  # manual disc-side sample (>= 200)
python scripts/validate_disc_heuristic.py                # accuracy + CI, threshold for prior.low_confidence
python scripts/gradcam.py --exp-dir results/A4_s42
python scripts/failure_cases.py --exp-dir results/A4_s42
python scripts/quantize_benchmark.py --exp-dir results/A4_s42
python scripts/model_complexity.py && python scripts/benchmark_memory.py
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
