# Running the experiments on the Linux lab PC (SSH)

Everything that goes into the paper is produced by the steps below. Each run writes
`results/<exp_id>/` with predictions, config, commit, environment and logs.

## 0. First: identify the GPU

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```
The lab PC was reported as an "RTX 2050 16 GB". That combination does not exist as an NVIDIA product: the RTX 2050 is a 4 GB laptop GPU. Check the real name and memory before planning. With 4 GB only physical batch 1 or 2 fits at 708x1024 (table below), and the time budget scales with the card's speed, so an RTX 2050 is several times slower than the RTX 5060 used for the measurements.

Pick the physical batch for your VRAM from the table and pass it as `EXTRA="train.batch_size=N"` to `run_all.sh`. The **effective batch is always 16** (`train.effective_batch_size`): gradient accumulation makes up the difference, so the choice affects speed and memory, not the optimisation protocol.

### Measured memory and speed (RTX 5060 Laptop 8 GB, AMP, deterministic, random tensors)

`python scripts/benchmark_memory.py` (CSV in `results/benchmark/memory_708x1024.csv` and `memory_512x736.csv`). The table gives peak reserved GiB for each physical batch and seconds per epoch (2,478 train + 531 val images, file I/O excluded) at the largest batch that fits in 8 GB.

| Model (708x1024) | bs 1 | bs 2 | bs 4 | bs 8 | s/epoch (bs) |
|---|---|---|---|---|---|
| CSANetMedical (proposed) | 1.61 | 3.07 | 5.71 | 11.16* | 172 (4) |
| EfficientNetB3Plain | 1.60 | 3.02 | 5.63 | 10.93* | 162 (4) |
| AGCNNMedical | 1.36 | 2.47 | 4.42 | 8.30* | 313 (4) |
| MARRNetMedical | 1.26 | 2.38 | 4.39 | 8.50* | 169 (4) |
| CAMCLMedical | 1.25 | 2.24 | 4.44 | 8.61* | 166 (4) |
| DRFNetBaseline | 0.70 | 1.01 | 1.74 | 2.92 | 62 (8) |
| CSANetSmall | 0.93 | 1.74 | 3.16 | 6.15 | 83 (8) |
| CSANetLarge | 2.81 | 5.36 | 9.80* | n/a | 428 (2) |

`*` exceeds 8 GB: on Windows it spilled into shared memory and ran 10-20x slower (time not usable); on Linux it fails with an out-of-memory error. Bayesian search at 512x736, batch 8: CSANetMedical 5.78 GiB / 96 s per epoch, B3 plain 5.70 / 72 s, AGCNN 4.63 / 146 s, MARRNet 4.41 / 91 s, CAMCL 4.59 / 82 s, DRFNet 1.58 / 36 s (CSANetLarge 9.92 GiB does not fit in 8 GB).

### Suggested physical batch (`train.batch_size`) at 708x1024

Leave about 1 GiB of margin. Values for 24 GB are extrapolated from the linear growth in the table.

| VRAM | B3 family (CSANetMedical, B3 plain) | AGCNN / MARRNet / CAMCL | DRFNet, CSANetSmall | CSANetLarge |
|---|---|---|---|---|
| 4 GB | 1 (2 is tight) | 2 | 4 | 1 |
| 8 GB | 4 | 4 | 8 | 2 |
| 12 GB | 4 | 8 | 8 | 4 |
| 16 GB | 8 | 8 | 16 | 4 |
| 24 GB | 16 (~22 GiB, est.) | 16 (~17 GiB, est.) | 16 | 8 (est.) |

Bayesian search (`bo.batch_size`, 512x736): 8 fits in 8 GB for every model except CSANetLarge. With 4 GB use `BO_EXTRA="bo.batch_size=2"`.

### Time budget for the whole plan (RTX 5060 speeds above)

| Block | Runs | Worst case (all epochs) |
|---|---|---|
| Bayesian search, 6 architectures x 50 trials x 10 epochs (512x736) | 300 trials | ~72 h (pruning reduces it) |
| Ablation A0-A6 + 4 λ values, 3 seeds (708x1024, 100 epochs max) | 33 | ~158 h |
| Baselines, 5 models x 3 seeds | 15 | ~73 h |
| Fused sensitivity analysis A0/A4 x 3 seeds | 6 | ~28 h |
| External APTOS, Grad-CAM, quantization (1000 latency runs), complexity, analysis | | < 2 h |
| **Total** | | **~330 h (about 14 days)** |

Early stopping (patience 10) normally ends a run well before 100 epochs. As an illustration only, if runs stop at 40 epochs and pruning halves the search, the total is about 140 h (about 6 days). On a slower GPU, multiply by the speed ratio.

## 1. Requirements

| Item | Requirement |
|---|---|
| OS | Linux x86-64 (Windows works too; see below) |
| Python | **>= 3.12** (numpy 2.5 / scipy 1.18 pins). Ubuntu 22.04 ships 3.10: use conda or uv (step 2) |
| GPU | NVIDIA, driver >= 570 (CUDA 12.8 wheels); memory as in section 0 |
| RAM | 16 GB or more (32 GB reported on the lab PC) |
| Disk | dataset (~3 GB), image cache at 708x1024 (~2-3 GB, estimate), about 45 MB per checkpoint (300 BO trials + 54 final runs, ~16 GB), APTOS 2019 (~10 GB). Plan for **40 GB** free |
| Internet | to install packages and download the ImageNet weights (step 2) |

## 2. Setup (once)

```bash
git clone <repo> && cd TRAINING-MODELS && git checkout revision-vico
# dataset (not versioned): dataset/fused_dataset/{0..4}/
# APTOS 2019 for external validation (Kaggle "aptos2019-blindness-detection"): train.csv + train_images/
PY=python3.12 bash scripts/linux/setup_env.sh      # aborts if Python < 3.12; prints nvidia-smi
```
If there is no Python >= 3.12:
```bash
conda env create -f environment.yml && conda activate dr-revision
# or: uv venv --python 3.12 .venv && source .venv/bin/activate && \
#     uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 && \
#     uv pip install -r requirements.txt
```
(With conda, change `source .venv/bin/activate` in `scripts/linux/*.sh` to `conda activate dr-revision`.)

**ImageNet weights**: `python scripts/fetch_weights.py`, which downloads to `$TORCH_HOME/hub/checkpoints`; `--check` verifies without downloading. On an isolated machine, copy that folder from a connected one: `rsync -av ~/.cache/torch/hub/checkpoints/ lab:~/.cache/torch/hub/checkpoints/`. Without the weights, training stops with an explicit error. `model.pretrained=false` is for smoke tests only.

## 3. Always inside tmux (or with nohup)

```bash
tmux new -s dr            # detach: Ctrl-b d ; re-attach: tmux attach -t dr
# or
APTOS_CSV=/data/aptos2019/train.csv APTOS_IMAGES=/data/aptos2019/train_images \
EXTRA="train.batch_size=4" nohup bash scripts/linux/run_all.sh 42 43 44 > results/run_all.log 2>&1 &
tail -f results/run_all.log ; nvidia-smi -l 30
```

## 4. Order of the steps

`scripts/linux/prepare.sh` covers steps 1-3. `scripts/linux/run_all.sh` covers steps 4-13.

1. **Tests and weights**: `python -m pytest tests -q`, then `python scripts/fetch_weights.py --check`.
2. **Image cache** at both resolutions:
   - `python scripts/prepare_dataset.py --workers 8` for 708x1024;
   - the same command with `data.image_size=[512,736]` for the search, plus `dataset=fused` for the sensitivity analysis.
3. **Normalisation check**: `python scripts/compute_norm_stats.py --out results/norm_stats_check.json --force --compare data/norm_stats.json`. The versioned statistics are never overwritten: `data/norm_stats.json` (708x1024) and `data/norm_stats_512.json` (512x736), plus the `_fused` versions. They differ by at most 1.9e-4. Then run `python scripts/smoke_test.py`, which must end with `SMOKE TEST PASSED`.
4. **Disc-side annotation** (once, by a person, on a machine with a display): `python scripts/annotate_disc_side.py --annotator NAME`, then `python scripts/validate_disc_heuristic.py`. Copy the recommended `prior.low_confidence` / `prior.low_confidence_threshold` into `config/config.yaml` (and commit) **before** step 5, so every run uses the same rule.
5. **Bayesian search per architecture**, with the same budget for every model, at 512x736: `python optimize_hyperparams.py --model <group>` writes `results/bo_<Model>/best_params_<Model>.yaml`.
6. **Proposed model, ablation and λ sweep** (708x1024): `python scripts/run_ablation.py --seeds 42 43 44`. It uses `best_params_CSANetMedical.yaml`. Explicit overrides (λ, flags) take precedence, and each run is checked against its `config_resolved.yaml`.
7. **Baselines**: `python scripts/run_baselines.py --seeds 42 43 44`. Each baseline uses its own `best_params_<Model>.yaml` and the same attention module and prior mechanisms where it has attention.
8. **Sensitivity analysis on EyePACS + APTOS**: `python scripts/run_ablation.py --dataset fused --only A0 A4 --lambdas --seeds 42 43 44`. Runs get the `fused_` prefix.
9. **External validation, APTOS 2019**: `python scripts/prepare_external.py --csv .../train.csv --images .../train_images`. It excludes training-pool APTOS ids and sha1 duplicates. Then, for each run, `python scripts/evaluate.py --exp-dir results/<exp_id> --external data/external_aptos_manifest.csv` writes `predictions_external.csv`.
10. **Image quality**: `python -m src.evaluation.quality --manifest data/manifest.csv --root dataset/fused_dataset --out-dir results/quality --splits train test`.
11. **Complexity** at 708x1024: `python scripts/model_complexity.py`.
12. **Grad-CAM and failure cases**:
    - `python scripts/gradcam.py --exp-dir results/A4_s42 --n 40`;
    - `python scripts/failure_cases.py --exp-dir results/A4_s42` (grade-1 false negatives and the 1↔0 and 3↔4 confusions).
13. **Deployment**: `python scripts/quantize_benchmark.py --exp-dir results/A4_s42`. Covers FP32/FP16/partial INT8 at 708x1024, 1000 timed runs, with the preprocessing timed separately. Then **tables**: `python scripts/analyze_results.py ...` (exact command in `run_all.sh`).

To run a single model by hand: `python scripts/train.py model=efficientnet_b3_plain seed=42 exp_id=B3plain_s42 hparams_file=results/bo_EfficientNetB3Plain/best_params_EfficientNetB3Plain.yaml`. For models without attention, the alignment loss and prior injection are switched off automatically, with a warning.

## 5. If it stops

* **Relaunch the same command.** Finished runs (those with `predictions_test.csv`) are skipped. An unfinished run directory is retrained from scratch (`overwrite=true` is added automatically). Each Optuna study resumes from its `study.db`.
* `train.py` refuses to reuse a `results/<exp_id>/` that already holds a run. Choose another `exp_id`, or pass `overwrite=true` on purpose.
* Failed runs (non-finite validation loss, missing weights, overrides not applied) exit with a non-zero code. They appear in `results/*_runs.csv` and in the `failed steps` line of `run_all.log`.
* CUDA out of memory: lower `train.batch_size` (or `bo.batch_size`). The effective batch stays 16.

## 6. Copy the results back

```bash
rsync -av --exclude '*.ckpt' lab:TRAINING-MODELS/results/ ./results/       # everything but checkpoints
rsync -av lab:TRAINING-MODELS/results/A4_s42/best.ckpt ./results/A4_s42/   # if needed locally
```
Keep:
- every `results/bo_*/study.db` and `best_params_*.yaml`;
- every `predictions_*.csv` (val, test, external, quantized);
- `config_resolved.yaml`, `git_commit.txt`, `env.txt` and `train_log.csv` of each run;
- `quantization.json`, `results/quality/`, `results/benchmark/`, `results/complexity/`, `results/disc_validation/`;
- `data/disc_side_annotations.csv`. Commit it, as it is versioned.

Only `results/tables/` is versioned in git.

## Windows

The same commands work with `.venv\Scripts\python.exe` (Python 3.14 tested). The torch INT8 backend on Windows is `onednn` (recorded in `quantization.json`).
