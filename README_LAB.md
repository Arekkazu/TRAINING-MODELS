# Running the experiments on the Linux lab PC (SSH)

Everything that goes into the paper is produced by the steps below. Each run writes
`results/<exp_id>/` with predictions, config, commit, environment and logs.

## 0. First: identify the GPU

```bash
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
```
The lab PC was reported as an "RTX 2050 16 GB". That combination does not exist as an NVIDIA product: the RTX 2050 is a 4 GB laptop GPU. Check the real name and memory before planning. With 4 GB only physical batch 1 or 2 fits at 708x1024 (table below), and the time budget scales with the card's speed, so an RTX 2050 is several times slower than the RTX 5060 used for the measurements.

Pick the physical batch **per model** for your VRAM from the table and pass it as `BATCH_MAP` (training) and `BO_BATCH_MAP` (searches) to `run_all.sh`, for example `BATCH_MAP="csanet_medical=4 efficientnet_b3_plain=4 agcnn_medical=4 marrnet_medical=4 camcl_medical=4 drfnet_baseline=8"`. A single `EXTRA="train.batch_size=N"` applies the same value to every model; then use the smallest value that fits all of them, and do not combine it with `BATCH_MAP` (EXTRA wins). The **effective batch is always 16** (`train.effective_batch_size`): gradient accumulation makes up the difference, so the choice affects speed and memory, not the optimisation protocol.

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

### Time budget per tier (RTX 5060 speeds above)

Explicit assumptions (estimates, not measurements of real runs):
- the epoch times are those in the tables above, excluding file I/O (use the image cache);
- final runs average **40 epochs** (early stopping, patience 10; maximum 100);
- the search runs 30 trials x 10 epochs per architecture, and MedianPruner stops about half of them after the 3 warm-up epochs, which is about 7 epochs per trial;
- "worst case" means no pruning and 100 epochs per run.

| Tier | Contents | Estimate | Worst case |
|---|---|---|---|
| **1** (essential) | search of 6 architectures (30 trials each) + A4 x 3 seeds + A0-A6 x 3 seeds + 5 baselines x 3 seeds + λ sweep (1 seed) + external APTOS + Grad-CAM/failure cases + quantization + quality + tables | **~110 h (~4.6 days)** | ~240 h |
| **2** (extensions) | λ sweep seeds 43/44 + fused (A4, B3 plain) x 3 seeds + seeds 45/46 for A4 and the best baseline + external + tables | **~35 h (~1.5 days)** | ~90 h |

Tier 1 breakdown at 40 epochs: search ~31 h (CSANet 5.6, B3 4.2, AGCNN 8.5, MARRNet 5.3, CAMCL 4.8, DRFNet 2.1); 18 CSANet-type runs ~34 h; A0 x 3 ~5 h; baselines ~29 h; λ sweep ~8 h; evaluation and analysis ~3 h. On another GPU, multiply by the speed ratio, which `scripts/benchmark_memory.py` measures in minutes.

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
git clone <repo-url> && cd TRAINING-MODELS && git checkout revision-vico
# if revision-vico is not on the remote: on the development PC
#   git bundle create revision-vico.bundle main..revision-vico
# copy the bundle, then on the lab PC (after cloning main):
#   git fetch /path/revision-vico.bundle revision-vico:revision-vico && git checkout revision-vico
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
APTOS_CSV=/data/aptos2019/train.csv APTOS_IMAGES=/data/aptos2019/train_images BATCH_MAP="csanet_medical=4 efficientnet_b3_plain=4 agcnn_medical=4 marrnet_medical=4 camcl_medical=4 drfnet_baseline=8" nohup bash scripts/linux/run_all.sh --tier 1 > results/run_tier1.log 2>&1 &
tail -f results/run_tier1.log ; nvidia-smi -l 30
```

## 4. Order of the steps

### Manual steps (before any training)

1. **Tests, weights and data**, all run by `scripts/linux/prepare.sh`:
   - `python -m pytest tests -q`;
   - `python scripts/fetch_weights.py`, which downloads the missing ImageNet weights; then `python scripts/fetch_weights.py --check`;
   - `python scripts/check_dataset.py [--aptos-images /data/aptos2019/train_images]`, which checks that every image of the manifests and of the external set is present and prints what to copy, with rsync examples.
   - What to copy: `dataset/fused_dataset/{0..4}/` (the pool; the manifests use `<grade>/<file>`), and APTOS 2019 `train.csv` + `train_images/` anywhere (`APTOS_CSV`, `APTOS_IMAGES`). Everything else comes with git.
2. **Image cache** at both resolutions, plus normalisation check and smoke test: `scripts/linux/prepare.sh`. The versioned statistics are never overwritten:
   - `data/norm_stats.json` (708x1024) and `data/norm_stats_512.json` (512x736), plus the `_fused` versions;
   - all are train split only; they differ by at most 1.9e-4.
3. **Disc-side annotation and validation: ALREADY DONE. Do not repeat it.**
   - The blind annotation (`data/disc_side_annotations.csv`, blind_v2) and its validation (`results/disc_validation/`, see `PROTOCOL.md`) are versioned.
   - The disc rule is frozen in `config/config.yaml`, and the manifests already contain the v2 disc side.
   - `scripts/preflight.py`, run at the start of every tier, checks that the versioned `summary.json` is blind and matches the config rule. Do not edit `prior.*` in the config.
   - To reproduce the development grid: `python scripts/dev_disc_grid.py` (development set only).

### Tier 1 — `bash scripts/linux/run_all.sh --tier 1`

The steps are ordered so that, if the run stops, the most important results already exist (`scripts/run_plan.py`):

1. pre-flight;
2. Bayesian search of the **proposed** model (512x736, 30 trials);
3. proposed A4 x seeds 42, 43, 44 (708x1024);
4. ablation A0-A6 x 3 seeds;
5. search of each baseline (same budget);
6. 5 baselines x 3 seeds, each with its own `best_params_<Model>.yaml`;
7. λ sweep {0, 0.12, 0.3, 0.5} with seed 42;
8. external APTOS 2019. `data/external_aptos_main.csv` is all of APTOS 2019 for the EyePACS models; `_fused` excludes the APTOS images of the fused manifest. Each run gets `predictions_external.csv` via `evaluate.py --external auto`;
9. Grad-CAM + failure cases (A4_s42);
10. quantization / latency at 708x1024, then `model_complexity.py` (parameters and FLOPs at 708x1024, Table 1);
11. image quality;
12. `analyze_results.py`, writing `results/tables/` and `results/tables/external/`.

The search of the baselines comes after the proposed model's ablation, rather than all searches first, so that an interruption leaves the core results finished.

### Tier 2 — `bash scripts/linux/run_all.sh --tier 2`

Tier 2 requires every `best_params_*.yaml` from tier 1. It aborts if any is missing and never relaunches a search.
1. λ sweep, seeds 43 and 44.
2. Fused sensitivity analysis (`dataset=fused`): A4 and EfficientNetB3Plain x 3 seeds, prefix `fused_`. The fused manifest keeps every EyePACS patient in the same split as the main manifest.
3. Seeds 45 and 46 for A4 and for the best baseline. The best baseline is the one with the lowest mean best validation CE over seeds 42-44, recorded in `results/tier2_best_baseline.json`.
4. External predictions for the new runs, then tables, including `results/tables/fused/`.

A tier never repeats a finished run (`predictions_test.csv` present).

Separately, if useful: `python scripts/benchmark_memory.py` (memory and time per model and batch on this GPU).
To run a single model by hand: `python scripts/train.py model=efficientnet_b3_plain seed=42 exp_id=B3plain_s42 hparams_file=results/bo_EfficientNetB3Plain/best_params_EfficientNetB3Plain.yaml`. For models without attention, the alignment loss and prior injection are switched off automatically, with a warning.

## 5. If it stops

* **Relaunch the same command.** Finished runs (those with `predictions_test.csv`) are skipped. An unfinished run directory is retrained from scratch (`overwrite=true` is added automatically). Each Optuna study resumes from its `study.db`.
* `train.py` refuses to reuse a `results/<exp_id>/` that already holds a run. Choose another `exp_id`, or pass `overwrite=true` on purpose.
* Failed runs (non-finite validation loss, missing weights, overrides not applied) exit with a non-zero code. They appear in `results/*_runs.csv` and in the `failed steps` line of the tier log.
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

Versioned in git under `results/`: only `results/tables/` (the final tables) and `results/disc_validation/` (disc-side protocol, development and test summaries, and error galleries). Everything else in `results/` stays local.
- The external manifests built on the lab PC go to `data/local/` (not versioned), so no tracked file changes there. The versioned `data/external_aptos_*.csv` are the reference, and `prepare_external.py` prints whether the new ones contain the same images.
- `git_commit.txt` of every run records `dirty: yes|no` and the changed files.

## Windows

The same commands work with `.venv\Scripts\python.exe` (Python 3.14 tested). The torch INT8 backend on Windows is `onednn` (recorded in `quantization.json`).
