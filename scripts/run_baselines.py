#!/usr/bin/env python
"""Train all architectures under the identical protocol, N seeds.

    python scripts/run_baselines.py --seeds 42 43 44 [--models agcnn_medical ...]
           [--prior-mode off|same] [--dry-run] [-- extra hydra overrides]

--prior-mode off (default): baselines keep their own attention modules but get
  neither prior injection nor the alignment loss (the anatomical prior is the
  contribution under test). ``same``: they receive the same prior mechanisms as
  the proposed model. Models without attention always run with both disabled.
exp_id = <ModelName>_s<seed>; results/<exp_id>/predictions_{val,test}.csv.
"""
import argparse

from _runner import run_all

MODELS = {  # config group -> class name
    "efficientnet_b3_plain": "EfficientNetB3Plain",
    "agcnn_medical": "AGCNNMedical",
    "marrnet_medical": "MARRNetMedical",
    "camcl_medical": "CAMCLMedical",
    "drfnet_baseline": "DRFNetBaseline",
    "csanet_small": "CSANetSmall",
    "csanet_large": "CSANetLarge",
}
NO_ATTENTION = {"efficientnet_b3_plain", "drfnet_baseline"}
DEFAULT = ["efficientnet_b3_plain", "agcnn_medical", "marrnet_medical", "camcl_medical", "drfnet_baseline"]


def build_jobs(seeds, models, prior_mode="off"):
    jobs = []
    for seed in seeds:
        for m in models:
            ov = [f"model={m}", f"seed={seed}"]
            if m in NO_ATTENTION or prior_mode == "off":
                ov += ["model.use_prior_injection=false", "loss.use_alignment_loss=false"]
            jobs.append((f"{MODELS[m]}_s{seed}", ov))
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--models", nargs="+", default=DEFAULT, choices=list(MODELS))
    ap.add_argument("--prior-mode", default="off", choices=["off", "same"])
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    args, extra = ap.parse_known_args(argv)
    extra = [e for e in extra if e != "--"]
    jobs = build_jobs(args.seeds, args.models, args.prior_mode)
    raise SystemExit(run_all(jobs, args.results_dir, args.dry_run, args.force, extra, "baseline_runs.csv"))


if __name__ == "__main__":
    main()
