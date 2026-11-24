#!/usr/bin/env python
"""Train the reference architectures under the identical protocol, N seeds.

    python scripts/run_baselines.py --seeds 42 43 44 [--models agcnn_medical ...]
           [--prior-mode same|off] [--dataset eyepacs|fused] [--allow-missing-bo]
           [--dry-run] [-- extra hydra overrides]

Each model uses ITS OWN Bayesian-search result
``results/bo_<ModelName>/best_params_<ModelName>.yaml`` (``optimize_hyperparams.py
--model <group>``, identical budget for every model). A model without that file
is SKIPPED and reported at the end (exit code != 0) while the other models still
run, unless --allow-missing-bo (then it trains with pre-search defaults and the
run is labelled ``<ModelName>_nobo_s<seed>``).

--prior-mode same (default, author decision): models with attention get the same
  prior injection + alignment loss as the proposed model; ``off``: attention
  without prior mechanisms. Models without attention always run with both off.
--dataset fused: sensitivity analysis on the EyePACS+APTOS manifest; exp_id
  gets the prefix ``fused_`` (hyper-parameters still from the EyePACS search).
exp_id = [fused_]<ModelName>_s<seed>; results/<exp_id>/predictions_{val,test}.csv.
"""
import argparse
import sys

import _bootstrap  # noqa: F401

from _runner import run_all
from src.training.protocol import (BASELINES, MODELS, apply_batch_map, baseline_overrides, best_params_path,
                                   exp_prefix, parse_batch_map)


def build_jobs(seeds, models, prior_mode="same", dataset="eyepacs", results_dir="results",
               allow_missing_bo=False, root=_bootstrap.ROOT):
    """Returns (jobs, skipped) where skipped lists the missing best_params files."""
    jobs, skipped = [], []
    for m in models:
        name = MODELS[m]
        hp = best_params_path(name, results_dir)
        has_bo = (root / hp).exists()
        if not has_bo and not allow_missing_bo:
            skipped.append(hp)
            continue
        for seed in seeds:
            ov = [f"model={m}", f"seed={seed}", f"dataset={dataset}", *baseline_overrides(m, prior_mode)]
            label = name
            if has_bo:
                ov.append(f"hparams_file={hp}")
            else:
                label = f"{name}_nobo"
            jobs.append((f"{exp_prefix(dataset)}{label}_s{seed}", ov))
    return jobs, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--models", nargs="+", default=BASELINES, choices=list(MODELS))
    ap.add_argument("--prior-mode", default="same", choices=["same", "off"])
    ap.add_argument("--dataset", default="eyepacs", choices=["eyepacs", "fused"])
    ap.add_argument("--allow-missing-bo", action="store_true")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--batch-map", nargs="*", default=[],
                    help="physical batch per model group, e.g. agcnn_medical=8 drfnet_baseline=8")
    args, extra = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    extra = [e for e in extra if e != "--"]
    jobs, skipped = build_jobs(args.seeds, args.models, args.prior_mode, args.dataset, args.results_dir,
                               args.allow_missing_bo)
    jobs = apply_batch_map(jobs, parse_batch_map(args.batch_map))
    failures = run_all(jobs, args.results_dir, args.dry_run, args.force, extra, "baseline_runs.csv")
    for hp in skipped:
        print(f"[skipped] missing Bayesian-search result {hp} (run optimize_hyperparams.py --model ...)")
    raise SystemExit(failures + len(skipped))


if __name__ == "__main__":
    main()
