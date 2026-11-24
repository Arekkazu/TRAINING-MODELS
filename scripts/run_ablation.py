#!/usr/bin/env python
"""Factorial ablation A0-A6 + lambda_att sweep on A4, N seeds, real training.

| ID | attention | prior injection | alignment loss | prior             |
|----|-----------|-----------------|----------------|-------------------|
| A0 | no        | no              | no             | -                 |  (EfficientNetB3Plain)
| A1 | yes       | no              | no             | -                 |
| A2 | yes       | yes             | no (lambda=0)  | anatomical        |
| A3 | yes       | no              | yes            | anatomical        |
| A4 | yes       | yes             | yes            | anatomical (proposed) |
| A5 | yes       | yes             | yes            | centered_gaussian |
| A6 | yes       | yes             | yes            | mirrored (control)|
+ A4 with lambda_att in --lambdas (exp_id A4_lam<value>_s<seed>).

    python scripts/run_ablation.py --seeds 42 43 44 [--lambdas 0 0.12 0.3 0.5]
           [--only A0 A4] [--dataset eyepacs|fused] [--allow-missing-bo] [--dry-run]
           [-- extra hydra overrides]

All runs use the proposed model's Bayesian-search result
results/bo_CSANetMedical/best_params_CSANetMedical.yaml (refused if missing unless
--allow-missing-bo); explicit overrides (lambda sweep, flags) take precedence.
--dataset fused prefixes exp_id with ``fused_`` (sensitivity analysis).
Each run = ``scripts/train.py`` -> results/[fused_]<ID>_s<seed>/ with predictions_{val,test}.csv.
"""
import argparse
import sys

import _bootstrap  # noqa: F401

from _runner import run_all
from src.training.protocol import apply_batch_map, best_params_path, exp_prefix, parse_batch_map

CSA = "model=csanet_medical"
ABLATIONS = {
    "A0": ["model=efficientnet_b3_plain", "loss.use_alignment_loss=false"],
    "A1": [CSA, "model.use_prior_injection=false", "loss.use_alignment_loss=false"],
    "A2": [CSA, "model.use_prior_injection=true", "loss.use_alignment_loss=false", "model.prior_type=anatomical"],
    "A3": [CSA, "model.use_prior_injection=false", "loss.use_alignment_loss=true", "model.prior_type=anatomical"],
    "A4": [CSA, "model.use_prior_injection=true", "loss.use_alignment_loss=true", "model.prior_type=anatomical"],
    "A5": [CSA, "model.use_prior_injection=true", "loss.use_alignment_loss=true", "model.prior_type=centered_gaussian"],
    "A6": [CSA, "model.use_prior_injection=true", "loss.use_alignment_loss=true", "model.prior_type=mirrored"],
}


def build_jobs(seeds, only=None, lambdas=(), dataset="eyepacs", hparams_file=None):
    jobs, pre = [], exp_prefix(dataset)
    common = [f"dataset={dataset}"] + ([f"hparams_file={hparams_file}"] if hparams_file else [])
    for seed in seeds:
        for aid, ov in ABLATIONS.items():
            if only and aid not in only:
                continue
            jobs.append((f"{pre}{aid}_s{seed}", [*ov, f"seed={seed}", *common]))
        for lam in lambdas:
            jobs.append((f"{pre}A4_lam{float(lam):g}_s{seed}",
                         [*ABLATIONS["A4"], f"loss.lambda_att={float(lam)}", f"seed={seed}", *common]))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--lambdas", nargs="*", type=float, default=[0.0, 0.12, 0.3, 0.5])
    ap.add_argument("--dataset", default="eyepacs", choices=["eyepacs", "fused"])
    ap.add_argument("--allow-missing-bo", action="store_true")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--batch-map", nargs="*", default=[],
                    help="physical batch per model group, e.g. csanet_medical=4 efficientnet_b3_plain=4")
    args, extra = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    extra = [e for e in extra if e != "--"]
    hp = best_params_path("CSANetMedical", args.results_dir)
    if not (_bootstrap.ROOT / hp).exists():
        if not args.allow_missing_bo:
            raise SystemExit(f"missing {hp}: run optimize_hyperparams.py --model csanet_medical first "
                             f"(or --allow-missing-bo for smoke tests)")
        hp = None
    if any(e.startswith("hparams_file=") for e in extra):
        hp = None  # explicit file given by the user
    jobs = apply_batch_map(build_jobs(args.seeds, args.only, args.lambdas, args.dataset, hp),
                           parse_batch_map(args.batch_map))
    raise SystemExit(run_all(jobs, args.results_dir, args.dry_run, args.force, extra, "ablation_runs.csv"))


if __name__ == "__main__":
    main()
