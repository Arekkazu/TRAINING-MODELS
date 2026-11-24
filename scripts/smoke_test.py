#!/usr/bin/env python
"""End-to-end smoke test of the whole pipeline on a tiny subset (NOT a result).

~10 images per grade and split, 1 epoch, small resolution, random init (no
weight download), 2 Bayesian trials. Everything goes to results/smoke/ and is
meaningless as a performance estimate; it only checks that every script runs
and that the output contract (predictions_*.csv, quantization.json) holds,
finishing with scripts/analyze_results.py on the smoke outputs.

    python scripts/smoke_test.py [--per-class 10] [--image-size 128 192] [--device auto]
"""
import argparse
import shutil
import subprocess
import sys
import time

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

ROOT = _bootstrap.ROOT
PY = sys.executable
OUT = "results/smoke"


def run(name, args, failures):
    print(f"\n=== [{name}] python {' '.join(args)}", flush=True)
    t0 = time.time()
    rc = subprocess.call([PY, *args], cwd=ROOT)
    print(f"=== [{name}] rc={rc} ({time.time() - t0:.0f}s)", flush=True)
    if rc != 0:
        failures.append(name)
    return rc


def check_predictions(path, failures):
    from src.training.engine import PRED_COLUMNS
    df = pd.read_csv(path)
    probs = df[[f"prob_{c}" for c in range(5)]].to_numpy()
    ok = (list(df.columns) == PRED_COLUMNS
          and np.allclose(probs.sum(1), 1.0, atol=1e-5)
          and (probs.argmax(1) == df["pred"].to_numpy()).all()
          and df["image_id"].is_unique)
    print(f"[contract] {path.relative_to(ROOT)}: {len(df)} rows, ok={ok}")
    if not ok:
        failures.append(f"contract:{path.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--image-size", nargs=2, type=int, default=[128, 192])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--keep", action="store_true", help="do not wipe results/smoke first")
    a = ap.parse_args()
    out = ROOT / OUT
    if out.exists() and not a.keep:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    h, w = a.image_size
    failures = []

    common = [f"data.max_per_class={a.per_class}", f"data.image_size=[{h},{w}]", "model.pretrained=false",
              "train.epochs=1", "data.num_workers=0", "data.use_cache=false", f"train.device={a.device}",
              "train.batch_size=8", "eval.batch_size=16", f"paths.norm_stats={OUT}/norm_stats.json"]

    run("norm_stats", ["scripts/compute_norm_stats.py", "--out", f"{OUT}/norm_stats.json", *common], failures)
    run("ablation A0,A4", ["scripts/run_ablation.py", "--seeds", "42", "--only", "A0", "A4", "--lambdas",
                           "--results-dir", OUT, "--", *common], failures)
    run("baselines", ["scripts/run_baselines.py", "--seeds", "42", "--models", "drfnet_baseline",
                      "camcl_medical", "--results-dir", OUT, "--", *common], failures)
    run("evaluate", ["scripts/evaluate.py", "--exp-dir", f"{OUT}/A4_s42"], failures)
    run("bayesian search", ["optimize_hyperparams.py", *common, "optuna.n_trials=2", "optuna.epochs_per_trial=1",
                            f"optuna.out_dir={OUT}/bo"], failures)
    run("train with best params", ["scripts/train.py", *common, f"hparams_file={OUT}/bo/best_params.yaml",
                                   "exp_id=A4bo_s42", f"paths.results_dir={OUT}"], failures)
    run("gradcam", ["scripts/gradcam.py", "--exp-dir", f"{OUT}/A4_s42", "--n", "4"], failures)
    run("failure cases", ["scripts/failure_cases.py", "--exp-dir", f"{OUT}/A4_s42", "--n-per-row", "2",
                          "--n-confusions", "2"], failures)
    run("model complexity", ["scripts/model_complexity.py", "--out", f"{OUT}/complexity",
                             f"data.image_size=[{h},{w}]"], failures)
    run("quantization", ["scripts/quantize_benchmark.py", "--exp-dir", f"{OUT}/A4_s42", "--runs", "20",
                         "--warmup", "5", "--calib-batches", "2"], failures)

    for p in sorted(out.glob("*/predictions_*.csv")):
        check_predictions(p, failures)

    run("analyze_results", ["scripts/analyze_results.py",
                            "--ablation", f"{OUT}/A0_s42", f"{OUT}/A4_s42",
                            "--baselines", f"{OUT}/DRFNetBaseline_s42", f"{OUT}/CAMCLMedical_s42",
                            "--proposed", "A4", "--n-boot", "200", "--out", f"{OUT}/tables"], failures)

    print("\n" + ("SMOKE TEST PASSED" if not failures else f"SMOKE TEST FAILED: {failures}"))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
