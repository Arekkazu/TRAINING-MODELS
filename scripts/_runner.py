"""Run scripts/train.py in a subprocess for a list of (exp_id, overrides)."""
from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify_resolved(out: Path, overrides) -> int:
    """Post-run check: every requested key=value is the effective value."""
    from omegaconf import OmegaConf
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.training.config import check_overrides_applied
    path = out / "config_resolved.yaml"
    if not path.exists():
        print(f"[verify] {path} missing")
        return 3
    cfg = OmegaConf.load(path)
    mech = {"loss.use_alignment_loss", "model.use_prior_injection"}
    bad = [b for b in check_overrides_applied(cfg, overrides)
           if not (b.split(":")[0] in mech and not cfg.model.use_attention)]
    if bad:
        print(f"[verify] {out.name}: overrides not effective: {bad}")
        return 4
    return 0


def run_all(jobs, results_dir: str = "results", dry_run: bool = False, force: bool = False,
            extra: list[str] | None = None, log_name: str = "runs_log.csv") -> int:
    """jobs: list of (exp_id, [overrides]). Skips finished runs unless force."""
    failures = 0
    log_path = ROOT / results_dir / log_name
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for exp_id, ov in jobs:
        out = ROOT / results_dir / exp_id
        cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), f"exp_id={exp_id}",
               f"paths.results_dir={results_dir}", *ov, *(extra or [])]
        if force or out.exists():  # incomplete previous attempt (no predictions_test.csv) or --force
            cmd.append("overwrite=true")
        printable = " ".join(c if " " not in c else f'"{c}"' for c in cmd[1:])
        if (out / "predictions_test.csv").exists() and not force:
            print(f"[skip] {exp_id} (predictions_test.csv exists)")
            continue
        print(f"[run] python {printable}", flush=True)
        if dry_run:
            continue
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=ROOT)
        if rc == 0:
            rc = verify_resolved(out, [*ov, *(extra or [])])
        failures += rc != 0
        new = not log_path.exists()
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["exp_id", "return_code", "seconds", "command"])
            w.writerow([exp_id, rc, round(time.time() - t0, 1), printable])
        if rc != 0:
            print(f"[fail] {exp_id} rc={rc}", flush=True)
    return failures
