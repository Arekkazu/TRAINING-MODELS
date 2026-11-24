#!/usr/bin/env python
"""Smoke test of the compute tiers (NOT a result): tier 1, tier 2, and tier 2 again.

    python scripts/smoke_tiers.py

Runs ``run_plan.py --smoke`` (tiny subset, 1 epoch, random init, 2 trials per
search, results/smoke_tiers/) with synthetic APTOS-like external images, then
checks that (a) both tiers end with 0 failed steps, (b) the expected runs exist,
and (c) a second tier-2 pass starts no training at all (everything is skipped).
"""
import shutil
import subprocess
import sys

import _bootstrap  # noqa: F401

from smoke_test import make_fake_external

ROOT = _bootstrap.ROOT
OUT = ROOT / "results" / "smoke_tiers"


def run(args):
    print(f"\n##### python scripts/run_plan.py {' '.join(args)}", flush=True)
    p = subprocess.run([sys.executable, "scripts/run_plan.py", *args], cwd=ROOT, capture_output=True, text=True)
    print(p.stdout[-6000:])
    if p.returncode:
        print(p.stderr[-3000:])
    return p.returncode, p.stdout


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    make_fake_external(OUT / "fake_aptos")
    ext = ["--aptos-csv", str(OUT / "fake_aptos" / "train.csv"), "--aptos-images", str(OUT / "fake_aptos" / "train_images")]
    problems = []
    rc1, _ = run(["--tier", "1", "--smoke", *ext])
    if rc1:
        problems.append(f"tier 1 rc={rc1}")
    rc2, _ = run(["--tier", "2", "--smoke", *ext])
    if rc2:
        problems.append(f"tier 2 rc={rc2}")
    expected = ["A4_s42", "A0_s42", "EfficientNetB3Plain_s42", "DRFNetBaseline_s42", "A4_lam0.3_s42",
                "fused_A4_s42", "fused_EfficientNetB3Plain_s42", "A4_s45"]
    for e in expected:
        if not (OUT / e / "predictions_test.csv").exists():
            problems.append(f"missing run {e}")
    if not (OUT / "A4_s42" / "predictions_external.csv").exists():
        problems.append("missing external predictions for A4_s42")
    if not (OUT / "tier2_best_baseline.json").exists():
        problems.append("missing tier2_best_baseline.json")
    rc3, out3 = run(["--tier", "2", "--smoke", *ext])
    started = [l for l in out3.splitlines() if l.startswith("[run]")]
    if rc3 or started:
        problems.append(f"second tier-2 pass rc={rc3}, started {len(started)} trainings: {started[:3]}")
    print("\n" + ("SMOKE TIERS PASSED" if not problems else f"SMOKE TIERS FAILED: {problems}"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
