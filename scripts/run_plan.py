#!/usr/bin/env python
"""Compute plan in two tiers (author decision, SPEC 5b), resumable.

    python scripts/run_plan.py --tier 1 [--aptos-csv ... --aptos-images ...] [--dry-run] [-- overrides]
    python scripts/run_plan.py --tier 2 [...]

Tier 1 (ordered so that, if interrupted, the most important results exist first):
   1. pre-flight (weights, blind disc validation, prior rule fixed)
   2. Bayesian search of the PROPOSED model (CSANetMedical)
   3. proposed model A4 x seeds 42, 43, 44
   4. ablation A0-A6 x seeds 42, 43, 44
   5. Bayesian search of each baseline (identical budget, optuna.n_trials = 30)
   6. 5 baselines x seeds 42, 43, 44 (each with its own best_params)
   7. lambda sweep {0, 0.12, 0.3, 0.5} on A4, seed 42 only
   8. external APTOS 2019 (if --aptos-csv/--aptos-images): manifests + predictions_external.csv
   9. Grad-CAM + failure cases (A4_s42)
  10. quantization / latency at 708x1024 (A4_s42)
  11. image quality (train/test)
  12. analyze_results (main, external)
Tier 2 (never relaunches a search; aborts if any best_params file is missing):
   1. lambda sweep: complete seeds 43, 44
   2. fused sensitivity analysis: A4 and EfficientNetB3Plain x seeds 42, 43, 44
   3. seeds 45, 46 for A4 and for the best baseline, chosen automatically as the
      lowest mean best validation CE over seeds 42-44 (recorded in
      results/tier2_best_baseline.json)
   4. external predictions for the new runs, analyze_results (main, fused, external)
Finished runs (predictions_test.csv present) are always skipped, so re-running a
tier only does what is missing. Exit code = number of failed steps.
--smoke runs the same steps on a tiny configuration in results/smoke_tiers/.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from src.training.protocol import BASELINES, MODELS, PROPOSED, best_params_path, parse_batch_map

ROOT = _bootstrap.ROOT
PY = sys.executable


@dataclass
class Plan:
    seeds: list = field(default_factory=lambda: [42, 43, 44])
    extra_seeds: list = field(default_factory=lambda: [45, 46])
    lambda_seed: int = 42
    lambdas: list = field(default_factory=lambda: [0.0, 0.12, 0.3, 0.5])
    ablations: list = field(default_factory=lambda: ["A0", "A1", "A2", "A3", "A4", "A5", "A6"])
    baselines: list = field(default_factory=lambda: list(BASELINES))
    results_dir: str = "results"
    train_overrides: list = field(default_factory=list)   # passed to every training run
    bo_overrides: list = field(default_factory=list)      # passed to every search
    preflight_args: list = field(default_factory=list)
    batch_map: list = field(default_factory=list)      # ["csanet_medical=4", ...]: train.batch_size per model
    bo_batch_map: list = field(default_factory=list)   # ["agcnn_medical=8", ...]: bo.batch_size per model
    check_external_images: bool = True  # smoke: the fake APTOS images are not the versioned external set
    gradcam_n: int = 40
    complexity_args: list = field(default_factory=list)
    quant_args: list = field(default_factory=list)
    n_boot: int = 2000


def smoke_plan(h: int = 128, w: int = 192) -> Plan:
    out = "results/smoke_tiers"
    norm = f"{out}/norm_stats.json"
    common = ["data.max_per_class=10", "model.pretrained=false", "train.epochs=1", "data.num_workers=0",
              "data.use_cache=false", "train.effective_batch_size=16", "eval.batch_size=16"]
    return Plan(seeds=[42], extra_seeds=[45], lambda_seed=42, lambdas=[0.3], ablations=["A0", "A4"],
                baselines=["efficientnet_b3_plain", "drfnet_baseline"], results_dir=out,
                train_overrides=[*common, f"data.image_size=[{h},{w}]", "train.batch_size=8",
                                 f"paths.norm_stats={norm}"],
                bo_overrides=[*common, f"bo.image_size=[{h},{w}]", "bo.batch_size=8", f"bo.norm_stats={norm}",
                              "optuna.n_trials=2", "optuna.epochs_per_trial=1", f"paths.results_dir={out}"],
                preflight_args=["--allow-no-disc-rule", "--skip-weights", "--skip-disc"],
                check_external_images=False,
                gradcam_n=2, complexity_args=["--models", "csanet_medical", f"data.image_size=[{h},{w}]"],
                quant_args=["--runs", "10", "--warmup", "2", "--calib-batches", "1"], n_boot=100)


class Runner:
    def __init__(self, plan: Plan, dry_run: bool = False):
        self.plan, self.dry_run, self.failed, self.log = plan, dry_run, [], []

    def step(self, name: str, args: list) -> int:
        cmd = [PY, *args]
        print(f"=== [{time.strftime('%F %T')}] {name}: python {' '.join(args)}", flush=True)
        self.log.append(name)
        if self.dry_run:
            return 0
        rc = subprocess.call(cmd, cwd=ROOT)
        print(f"=== [{time.strftime('%F %T')}] {name} {'OK' if rc == 0 else f'FAILED rc={rc}'}", flush=True)
        if rc != 0:
            self.failed.append(name)
        return rc

    # ------------------------------------------------------------------ building blocks
    def rd(self) -> str:
        return self.plan.results_dir

    def ablation(self, name, seeds, only=None, lambdas=(), dataset="eyepacs"):
        args = ["scripts/run_ablation.py", "--seeds", *map(str, seeds), "--results-dir", self.rd(),
                "--dataset", dataset, "--lambdas", *map(str, lambdas)]
        if only:
            args += ["--only", *only]
        if self.plan.batch_map:
            args += ["--batch-map", *self.plan.batch_map]
        return self.step(name, [*args, "--", *self.plan.train_overrides])

    def baselines(self, name, seeds, models, dataset="eyepacs"):
        bm = ["--batch-map", *self.plan.batch_map] if self.plan.batch_map else []
        return self.step(name, ["scripts/run_baselines.py", "--seeds", *map(str, seeds), "--models", *models,
                                "--results-dir", self.rd(), "--dataset", dataset, *bm, "--",
                                *self.plan.train_overrides])

    def bo(self, group):
        bs = parse_batch_map(self.plan.bo_batch_map).get(group)
        return self.step(f"bo_{group}", ["optimize_hyperparams.py", "--model", group, *self.plan.bo_overrides,
                                         *([f"bo.batch_size={bs}"] if bs else [])])

    def external(self, csv, images):
        if not (csv and images):
            print("external validation skipped (no --aptos-csv/--aptos-images)")
            return
        out_dir = "data/local" if self.rd() == "results" else f"{self.rd()}/external"
        self.step("prepare_external", ["scripts/prepare_external.py", "--csv", csv, "--images", images,
                                       "--out-dir", out_dir])
        for d in sorted((ROOT / self.rd()).glob("*_s*")):
            if (d / "best.ckpt").exists() and (d / "predictions_test.csv").exists() \
                    and not (d / "predictions_external.csv").exists():
                variant = "fused" if d.name.startswith("fused_") else "main"
                self.step(f"external_{d.name}", ["scripts/evaluate.py", "--exp-dir", str(d.relative_to(ROOT)),
                                                 "--external", f"{out_dir}/external_aptos_{variant}.csv"])

    def analyze(self, name, out, ablation=(), baselines=(), proposed="A4", files=False):
        root = ROOT / self.rd()

        def existing(patterns):
            found = []
            for p in patterns:
                found += [str(x.relative_to(ROOT)) for x in sorted(root.glob(p))]
            return found
        abl, base = existing(ablation), existing(baselines)
        if not abl and not base:
            print(f"{name}: nothing to analyse yet")
            return
        args = ["scripts/analyze_results.py", "--proposed", proposed, "--n-boot", str(self.plan.n_boot),
                "--out", f"{self.rd()}/{out}"]
        if abl:
            args += ["--ablation", *abl]
        if base:
            args += ["--baselines", *base]
        q = ROOT / self.rd() / "quality"
        if (q / "quality_test.csv").exists() and not files:
            args += ["--quality-train", f"{self.rd()}/quality/quality_train.csv",
                     "--quality-test", f"{self.rd()}/quality/quality_test.csv"]
        self.step(name, args)

    # ------------------------------------------------------------------ tiers
    def tier1(self, aptos_csv=None, aptos_images=None):
        p = self.plan
        pre = [*p.preflight_args,
               *(["--aptos-images", aptos_images] if aptos_images and p.check_external_images else [])]
        if self.step("preflight", ["scripts/preflight.py", *pre]) != 0 and not self.dry_run:
            return
        self.bo(PROPOSED)
        self.ablation("proposed_A4", p.seeds, only=["A4"])
        self.ablation("ablation", p.seeds, only=[a for a in p.ablations if a != "A4"])
        for g in p.baselines:
            self.bo(g)
        self.baselines("baselines", p.seeds, p.baselines)
        self.ablation("lambda_sweep_1seed", [p.lambda_seed], only=["none"], lambdas=p.lambdas)
        self.external(aptos_csv, aptos_images)
        a4 = f"{self.rd()}/A4_s{p.seeds[0]}"
        self.step("gradcam", ["scripts/gradcam.py", "--exp-dir", a4, "--n", str(p.gradcam_n)])
        self.step("failure_cases", ["scripts/failure_cases.py", "--exp-dir", a4])
        self.step("quantization", ["scripts/quantize_benchmark.py", "--exp-dir", a4, *p.quant_args])
        self.step("model_complexity", ["scripts/model_complexity.py", "--out", f"{self.rd()}/complexity",
                                       *p.complexity_args])
        self.quality()
        self.analyze_main()

    def tier2(self, aptos_csv=None, aptos_images=None):
        p = self.plan
        groups = [PROPOSED, *p.baselines]
        missing = [best_params_path(MODELS[g], self.rd()) for g in groups
                   if not (ROOT / best_params_path(MODELS[g], self.rd())).exists()]
        if missing:
            print("tier 2 needs the Bayesian-search results of tier 1 (it never relaunches a search); missing:\n  "
                  + "\n  ".join(missing))
            self.failed.append("missing_best_params")
            return
        rest = [s for s in p.seeds if s != p.lambda_seed]
        if rest:
            self.ablation("lambda_sweep_other_seeds", rest, only=["none"], lambdas=p.lambdas)
        self.ablation("fused_A4", p.seeds, only=["A4"], dataset="fused")
        self.baselines("fused_B3plain", p.seeds, ["efficientnet_b3_plain"], dataset="fused")
        best = self.best_baseline()
        self.ablation("extra_seeds_A4", p.extra_seeds, only=["A4"])
        if best:
            self.baselines(f"extra_seeds_{best}", p.extra_seeds, [best])
        self.external(aptos_csv, aptos_images)
        self.analyze_main()
        self.analyze("analyze_fused", "tables/fused", baselines=["fused_A4_s*", "fused_EfficientNetB3Plain_s*"],
                     proposed="fused_A4")

    def best_baseline(self) -> str | None:
        """Baseline with the lowest mean best validation CE over the tier-1 seeds."""
        scores = {}
        for g in self.plan.baselines:
            vals = []
            for s in self.plan.seeds:
                f = ROOT / self.rd() / f"{MODELS[g]}_s{s}" / "summary.yaml"
                if f.exists():
                    v = (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get("best_val_ce")
                    if v is not None:
                        vals.append(float(v))
            if len(vals) == len(self.plan.seeds):
                scores[g] = sum(vals) / len(vals)
        rec = {"criterion": "lowest mean best_val_ce over seeds " + ",".join(map(str, self.plan.seeds)),
               "scores": scores, "best": min(scores, key=scores.get) if scores else None}
        out = ROOT / self.rd() / "tier2_best_baseline.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not self.dry_run:
            out.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        print(f"[tier2] best baseline: {rec['best']} {scores}")
        return rec["best"]

    def quality(self):
        if self.rd() != "results":
            print("quality: skipped outside results/ (smoke)")
            return
        self.step("quality", ["-m", "src.evaluation.quality", "--manifest", "data/manifest.csv", "--root",
                              "dataset/fused_dataset", "--out-dir", "results/quality", "--splits", "train", "test"])

    def analyze_main(self):
        p = self.plan
        self.analyze("analyze", "tables", ablation=[f"{a}_s*" for a in p.ablations] + ["A4_lam*_s*"],
                     baselines=[f"{MODELS[g]}_s*" for g in p.baselines] + ["A4_s*"])
        ext = [f"{n}_s*/predictions_external.csv" for n in
               [*p.ablations, *[MODELS[g] for g in p.baselines]]]
        self.analyze("analyze_external", "tables/external", baselines=ext, files=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tier", type=int, choices=[1, 2], required=True)
    ap.add_argument("--aptos-csv", default=None)
    ap.add_argument("--aptos-images", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--allow-no-disc-rule", action="store_true")
    ap.add_argument("--bo-overrides", nargs="*", default=[], help="extra overrides for every search, e.g. bo.batch_size=4")
    ap.add_argument("--batch-map", nargs="*", default=[],
                    help="physical train.batch_size per model group (README_LAB table), e.g. csanet_medical=4 "
                         "agcnn_medical=8; the effective batch stays 16")
    ap.add_argument("--bo-batch-map", nargs="*", default=[], help="bo.batch_size per model group")
    a, extra = ap.parse_known_args(argv)
    extra = [e for e in extra if e != "--"]
    plan = smoke_plan() if a.smoke else Plan()
    plan.train_overrides += extra
    plan.bo_overrides += a.bo_overrides
    plan.batch_map += a.batch_map
    plan.bo_batch_map += a.bo_batch_map
    parse_batch_map(plan.batch_map), parse_batch_map(plan.bo_batch_map)  # validate early
    if a.allow_no_disc_rule:
        plan.preflight_args.append("--allow-no-disc-rule")
    r = Runner(plan, a.dry_run)
    if a.smoke and not a.dry_run and not (ROOT / plan.results_dir / "norm_stats.json").exists():
        r.step("smoke_norm_stats", ["scripts/compute_norm_stats.py", "--out", f"{plan.results_dir}/norm_stats.json",
                                    *[o for o in plan.train_overrides if not o.startswith("paths.norm_stats")]])
    (r.tier1 if a.tier == 1 else r.tier2)(a.aptos_csv, a.aptos_images)
    print(f"tier {a.tier}: failed steps {len(r.failed)} {r.failed}")
    sys.exit(len(r.failed))


if __name__ == "__main__":
    main()
