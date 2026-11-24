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
           [--only A0 A4] [--dry-run] [-- extra hydra overrides, e.g. hparams_file=...]

Each run = ``scripts/train.py`` -> results/<ID>_s<seed>/ with predictions_{val,test}.csv.
"""
import argparse

from _runner import run_all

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


def build_jobs(seeds, only=None, lambdas=()):
    jobs = []
    for seed in seeds:
        for aid, ov in ABLATIONS.items():
            if only and aid not in only:
                continue
            jobs.append((f"{aid}_s{seed}", [*ov, f"seed={seed}"]))
        for lam in lambdas:
            jobs.append((f"A4_lam{float(lam):g}_s{seed}", [*ABLATIONS["A4"], f"loss.lambda_att={float(lam)}",
                                                          f"seed={seed}"]))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--lambdas", nargs="*", type=float, default=[0.0, 0.12, 0.3, 0.5])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args, extra = ap.parse_known_args(argv)
    extra = [e for e in extra if e != "--"]
    jobs = build_jobs(args.seeds, args.only, args.lambdas)
    raise SystemExit(run_all(jobs, args.results_dir, args.dry_run, args.force, extra, "ablation_runs.csv"))


if __name__ == "__main__":
    main()
