#!/usr/bin/env python
"""Pre-flight checks before the Bayesian search / final runs (audit v2, N5).

    python scripts/preflight.py [--allow-no-disc-rule]

Fails (exit 1) with a clear message unless:
  * the ImageNet weights of every backbone are in $TORCH_HOME;
  * the BLIND disc-side annotation was validated: results/disc_validation/summary.json
    exists and was computed from protocol blind_v2 annotations;
  * ``prior.low_confidence`` in config/config.yaml is no longer ``none`` (the rule
    chosen from that validation must be fixed BEFORE the search, because changing it
    later invalidates every run). ``--allow-no-disc-rule`` accepts ``none`` on purpose
    (e.g. when the validation shows the heuristic needs no fallback); the decision is
    printed so it ends up in the run log.
"""
import argparse
import json
import sys

import _bootstrap  # noqa: F401

from src.models.weights import BACKBONES, weights_file


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-no-disc-rule", action="store_true")
    ap.add_argument("--validation", default="results/disc_validation/summary.json")
    ap.add_argument("--skip-weights", action="store_true", help="smoke tests only (pretrained=false)")
    ap.add_argument("--skip-disc", action="store_true", help="smoke tests only")
    a = ap.parse_args(argv)
    root = _bootstrap.ROOT
    errors = []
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
    rule = cfg.prior.get("low_confidence", "none")
    if rule == "none" and not a.allow_no_disc_rule:
        errors.append("prior.low_confidence is 'none' in config/config.yaml: set the rule recommended by "
                      "the disc validation (and commit it) or pass --allow-no-disc-rule explicitly")
    print(f"[preflight] prior.low_confidence={rule}, threshold={cfg.prior.get('low_confidence_threshold')}")
    if errors:
        for e in errors:
            print(f"[preflight] ERROR: {e}")
        sys.exit(1)
    print("[preflight] OK")


if __name__ == "__main__":
    main()
