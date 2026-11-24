"""Final-audit fixes: F1 (no self-comparison of single files), hidden GPU, git_commit.txt."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_single_file_is_not_its_own_val(tmp_path):
    from src.evaluation.analysis import find_prediction_files
    run = tmp_path / "A4_s42"
    run.mkdir()
    ext = run / "predictions_external.csv"
    ext.write_text("x")
    assert find_prediction_files([str(ext)], "test") == [ext]
    assert find_prediction_files([str(ext)], "val") == []           # no sibling: nothing, not itself
    (run / "predictions_val.csv").write_text("x")
    assert find_prediction_files([str(ext)], "val") == [run / "predictions_val.csv"]
    assert find_prediction_files([str(run)], "test") == []           # directories: unchanged behaviour


def test_env_report_with_hidden_gpu():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    code = ("import torch; from src.training.engine import env_report, resolve_device; "
            "d = resolve_device('auto'); print(d); print(env_report(d))")
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.splitlines()[0] == "cpu" and "cudnn:" in p.stdout


def test_git_commit_records_dirty_state():
    from src.training.engine import git_commit
    lines = git_commit().splitlines()
    assert len(lines[0]) == 40 and lines[1] in ("dirty: yes", "dirty: no")
    if lines[1] == "dirty: yes":
        assert lines[2].startswith("changed files")
