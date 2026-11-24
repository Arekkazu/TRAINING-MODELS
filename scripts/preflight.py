#!/usr/bin/env python
"""Pre-flight checks before the Bayesian search / final runs (audit v2, N5).

    python scripts/preflight.py [--allow-no-disc-rule]

Fails (exit 1) with a clear message unless:
  * every image of the manifests (and of the external set, with --aptos-images) is
    on this machine (scripts/check_dataset.py; --skip-dataset for smoke tests);
  * the ImageNet weights of every backbone are in $TORCH_HOME;
  * the BLIND disc-side annotation was validated: results/disc_validation/summary.json
    exists and was computed from protocol blind_v2 annotations;
  * the disc rule in config/config.yaml (prior.low_confidence, low/high thresholds,
    disc_heuristic) is exactly the one recorded in that summary.json (rule chosen on
    the development set and evaluated once on the blind set, PROTOCOL.md). It must be
    fixed BEFORE the search, because changing it later invalidates every run.
    ``--allow-no-disc-rule`` skips the rule comparison (smoke tests).
"""
import argparse
import json
import sys

import _bootstrap  # noqa: F401

from src.models.weights import BACKBONES, weights_file


def config_rule(cfg) -> dict:
    p = cfg.prior
    return {"mode": str(p.get("low_confidence", "none")), "t_low": float(p.get("low_confidence_threshold", 0.0)),
            "t_high": None if p.get("high_confidence_threshold") is None else float(p.high_confidence_threshold),
            "disc_heuristic": str(p.get("disc_heuristic", "v1"))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-no-disc-rule", action="store_true")
    ap.add_argument("--validation", default="results/disc_validation/summary.json")
    ap.add_argument("--skip-weights", action="store_true", help="smoke tests only (pretrained=false)")
    ap.add_argument("--skip-disc", action="store_true", help="smoke tests only")
    ap.add_argument("--skip-dataset", action="store_true", help="smoke tests only")
    ap.add_argument("--aptos-images", default=None)
    a = ap.parse_args(argv)
    root = _bootstrap.ROOT
    errors = []
    if not a.skip_dataset:
        from check_dataset import main as check_dataset
        try:
            check_dataset(["--aptos-images", a.aptos_images] if a.aptos_images else [])
        except SystemExit as e:
            if e.code:
                errors.append("dataset images missing (see the check_dataset output above)")
    missing = [] if a.skip_weights else [n for n in BACKBONES if not weights_file(n).exists()]
    if missing:
        errors.append(f"ImageNet weights missing for {missing}: run 'python scripts/fetch_weights.py'")
    summ = root / a.validation
    if a.skip_disc:
        print("[preflight] disc validation check skipped (smoke)")
    elif not summ.exists():
        errors.append(f"{a.validation} not found: annotate (scripts/annotate_disc_side.py, blind) and run "
                      f"scripts/validate_disc_heuristic.py first (README_LAB.md, manual step 3)")
    else:
        s = json.loads(summ.read_text(encoding="utf-8"))
        if s.get("protocols") != ["blind_v2"]:
            errors.append(f"{a.validation} was not computed from blind (blind_v2) annotations: {s.get('protocols')}")
        cfg = _bootstrap.compose([])
        current = config_rule(cfg)
        if not a.allow_no_disc_rule and s.get("rule") != current:
            errors.append(f"disc rule in config {current} differs from the validated rule {s.get('rule')} "
                          f"in {a.validation}")
    cfg = _bootstrap.compose([])
    print(f"[preflight] disc rule: {config_rule(cfg)}")
    if errors:
        for e in errors:
            print(f"[preflight] ERROR: {e}")
        sys.exit(1)
    print("[preflight] OK")


if __name__ == "__main__":
    main()
