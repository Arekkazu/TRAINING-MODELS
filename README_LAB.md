# Running the experiments on the Linux lab PC (SSH)

Everything that goes into the paper is produced by the steps below. Each run writes
`results/<exp_id>/` with predictions, config, commit, environment and logs.

## 1. Requirements

| Item | Requirement |
|---|---|
| OS | Linux x86-64 (Windows works too; see below) |
| Python | **>= 3.12** (numpy 2.5 / scipy 1.18 pins). Ubuntu 22.04 ships 3.10: use conda or uv (step 2) |
| GPU | NVIDIA, driver >= 570 (CUDA 12.8 wheels). **>= 8 GB VRAM**: CSANetMedical, batch 8, 512x736, AMP needs 5.2 GiB peak. `CSANetLarge` needs 9.4 GiB (not in the default runs) |
| Disk | dataset (~3 GB) + image cache (~1-2 GB, estimate) + about 45 MB per checkpoint (50 BO trials + 33 ablation runs + 15 baseline runs ~ 4.5 GB). Plan for at least 15 GB free |
| Internet | only to install packages and download the ImageNet weights once (step 2) |

**Measured speed** (RTX 5060 Laptop, 512x736, batch 8, AMP, deterministic): about 0.23 s per
training step, so about **70 s per epoch** over the 2,478 training images. The first step
of each process takes about 25 s extra (CUDA kernel set-up). File I/O was not included in
that measurement: use the image cache (step 3).

Rough time budget at that speed (other GPUs scale accordingly; early stopping usually ends sooner):
* Bayesian search: 50 trials x 10 epochs, at most about 10 h (pruned trials stop earlier).
* One full training run: at most 100 epochs, about 2 h. In practice early stopping (patience 10) ends it sooner.
* Ablation (A0-A6 + 4 lambda values) x 3 seeds = 33 runs, and baselines 5 x 3 = 15 runs: from one day to a few days in total.

## 2. Setup (once)

```bash
git clone <repo> && cd TRAINING-MODELS && git checkout revision-vico
# dataset (not versioned): dataset/fused_dataset/{0..4}/
PY=python3.12 bash scripts/linux/setup_env.sh      # aborts if Python < 3.12
```
If there is no Python >= 3.12:
```bash
conda env create -f environment.yml && conda activate dr-revision
# or: uv venv --python 3.12 .venv && source .venv/bin/activate && \
#     uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 && \
#     uv pip install -r requirements.txt
```
(With conda, edit `source .venv/bin/activate` in `scripts/linux/*.sh` to `conda activate dr-revision`.)

**ImageNet weights.** Every backbone (EfficientNet-B0/B2/B3/B5, ResNet-34/50, DenseNet-121) needs its torchvision weights in `$TORCH_HOME/hub/checkpoints` (default `~/.cache/torch/hub/checkpoints`).
```bash
python scripts/fetch_weights.py           # with internet: downloads what is missing
python scripts/fetch_weights.py --check   # offline check (exit 1 if anything is missing)
```
If the lab PC has no internet, run `fetch_weights.py` on another machine and copy the folder:
`rsync -av ~/.cache/torch/hub/checkpoints/ lab:~/.cache/torch/hub/checkpoints/`.
Without the weights, training stops with an explicit error. `model.pretrained=false` is for smoke tests only.

## 3. Always inside tmux (or with nohup)

An SSH disconnection kills foreground jobs.
```bash
tmux new -s dr            # detach: Ctrl-b d ; re-attach: tmux attach -t dr
# or
nohup bash scripts/linux/run_all.sh 42 43 44 > results/run_all.log 2>&1 &
tail -f results/run_all.log
nvidia-smi -l 30          # GPU use
```

## 4. Order of the steps

`scripts/linux/prepare.sh` covers steps 1-3 and `scripts/linux/run_all.sh` covers steps 4-12, in this order:

1. **Tests and weights**: `python -m pytest tests -q`, `python scripts/fetch_weights.py --check`.
2. **Image cache**: `python scripts/prepare_dataset.py --workers 8` (`data/cache/512x736/`).
3. **Normalisation check**: `python scripts/compute_norm_stats.py --out results/norm_stats_check.json --force --compare data/norm_stats.json`. The versioned `data/norm_stats.json` (train split only) is never overwritten. Then run the smoke test, `python scripts/smoke_test.py`, which must end with `SMOKE TEST PASSED`.
4. **Bayesian search**: `python optimize_hyperparams.py`. Writes `results/bo_CSANetMedical/{study.db, best_params.yaml, trials.csv}`.
5. **Final model and ablation**: `python scripts/run_ablation.py --seeds 42 43 44 -- hparams_file=results/bo_CSANetMedical/best_params.yaml`. A4 is the proposed model. Explicit overrides (for example the λ sweep, `loss.lambda_att=...`) take precedence over `best_params.yaml`, and every run is checked afterwards against its `config_resolved.yaml`.
6. **Baselines**: `python scripts/run_baselines.py --seeds 42 43 44`. The baseline protocol is still pending an author decision.
7. **Image quality**: `python -m src.evaluation.quality --manifest data/manifest.csv --root dataset/fused_dataset --out-dir results/quality --splits train test`.
8. **Complexity**: `python scripts/model_complexity.py`.
9. **Grad-CAM**: `python scripts/gradcam.py --exp-dir results/A4_s42 --n 40`.
10. **Failure cases**: `python scripts/failure_cases.py --exp-dir results/A4_s42`. Shows grade-1 false negatives and the 1↔0 and 3↔4 confusions.
11. **Deployment**: `python scripts/quantize_benchmark.py --exp-dir results/A4_s42`. Covers FP32/FP16/INT8, with 1000 timed runs and preprocessing timed separately.
12. **Tables**: `python scripts/analyze_results.py ...` (exact command in `run_all.sh`) writes `results/tables/`.

To train a single model by hand: `python scripts/train.py model=efficientnet_b3_plain seed=42 exp_id=B3plain_s42`. For models without attention, the alignment loss and prior injection are switched off automatically, with a warning.

## 5. If it stops

* **Relaunch the same command.** Finished runs (those with `predictions_test.csv`) are skipped. An unfinished run directory is retrained from scratch (`overwrite=true` is added automatically). The Optuna study resumes from `study.db`.
* `train.py` refuses to reuse a `results/<exp_id>/` that already holds a run. Choose another `exp_id`, or pass `overwrite=true` on purpose.
* Runs that fail (non-finite validation loss, missing weights) exit with a non-zero code. They are listed in `results/ablation_runs.csv` / `results/baseline_runs.csv` and in the `failed steps` line of `run_all.log`.
* CUDA out of memory: lower `train.batch_size=4 train.accumulate_grad_batches=2`, which keeps the effective batch at 8, and record it.

## 6. Copy the results back

```bash
# from your machine; checkpoints are large and only needed for Grad-CAM / quantization
rsync -av --exclude '*.ckpt' lab:TRAINING-MODELS/results/ ./results/
rsync -av lab:TRAINING-MODELS/results/A4_s42/best.ckpt ./results/A4_s42/        # if needed
# or: scp -r lab:TRAINING-MODELS/results/tables ./results/
```
Keep `results/bo_CSANetMedical/study.db`, every `predictions_*.csv`, `config_resolved.yaml`, `git_commit.txt`, `env.txt`, `train_log.csv`, `quantization.json` and `results/quality/`. Only `results/tables/` is versioned in git.

## Windows

The same commands work with `.venv\Scripts\python.exe` (Python 3.14 tested). The torch INT8 backend on Windows is `onednn` (recorded in `quantization.json`).
