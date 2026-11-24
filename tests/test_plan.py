"""Compute tiers (run_plan.py) without training: order, guards, best-baseline choice."""
import json

import yaml

import run_plan
from src.training.protocol import BASELINES, MODELS, PROPOSED, best_params_path


def _runner(tmp_path, monkeypatch):
    monkeypatch.setattr(run_plan, "ROOT", tmp_path)
    plan = run_plan.Plan(results_dir="results")
    return run_plan.Runner(plan, dry_run=True)


def test_tier1_order_puts_the_proposed_model_first(tmp_path, monkeypatch):
    r = _runner(tmp_path, monkeypatch)
    r.tier1()
    log = r.log
    assert log[:4] == ["preflight", "bo_csanet_medical", "proposed_A4", "ablation"]
    assert log.index("baselines") > max(log.index(f"bo_{g}") for g in BASELINES)
    assert log.index("lambda_sweep_1seed") > log.index("baselines")
    assert log.index("gradcam") < log.index("failure_cases") < log.index("quantization")


def test_tier2_aborts_without_bo_results(tmp_path, monkeypatch):
    r = _runner(tmp_path, monkeypatch)
    r.tier2()
    assert r.failed == ["missing_best_params"] and r.log == []


def test_tier2_steps_and_best_baseline(tmp_path, monkeypatch):
    r = _runner(tmp_path, monkeypatch)
    for g in [PROPOSED, *BASELINES]:
        f = tmp_path / best_params_path(MODELS[g], "results")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("params: {}\n")
    for g, v in zip(BASELINES, [1.2, 0.9, 1.0, 1.1, 1.3]):
        for s in (42, 43, 44):
            d = tmp_path / "results" / f"{MODELS[g]}_s{s}"
            d.mkdir(parents=True)
            (d / "summary.yaml").write_text(yaml.safe_dump({"best_val_ce": v + 0.01 * s}))
    r.dry_run = False  # best_baseline writes its record; the steps below stay dry
    best = r.best_baseline()
    assert best == "agcnn_medical"
    rec = json.loads((tmp_path / "results" / "tier2_best_baseline.json").read_text())
    assert rec["best"] == "agcnn_medical" and "lowest mean best_val_ce" in rec["criterion"]
    r.dry_run = True
    r.log.clear()
    r.tier2()
    assert r.log[:3] == ["lambda_sweep_other_seeds", "fused_A4", "fused_B3plain"]
    assert "extra_seeds_A4" in r.log and "extra_seeds_agcnn_medical" in r.log


def test_default_search_budget_is_30_trials():
    from src.training.config import compose
    assert compose([]).optuna.n_trials == 30


def test_batch_map_per_model():
    import pytest as _pytest

    from run_ablation import build_jobs as abl_jobs
    from src.training.protocol import apply_batch_map, parse_batch_map
    bm = parse_batch_map(["csanet_medical=4", "efficientnet_b3_plain=2"])
    jobs = apply_batch_map(abl_jobs([42], only=["A0", "A4"]), bm)
    by_id = {e: ov for e, ov in jobs}
    assert "train.batch_size=2" in by_id["A0_s42"] and "train.batch_size=4" in by_id["A4_s42"]
    with _pytest.raises(ValueError):
        parse_batch_map(["nonexistent=4"])


def test_tier1_includes_model_complexity(tmp_path, monkeypatch):
    r = _runner(tmp_path, monkeypatch)
    r.tier1()
    assert "model_complexity" in r.log
