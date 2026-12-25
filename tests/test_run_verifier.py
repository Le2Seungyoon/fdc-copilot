import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_verifier", ROOT / "scripts" / "run_verifier.py")
rv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rv)


def _run(*args):
    return subprocess.run(
        [sys.executable, "scripts/run_verifier.py", *args], capture_output=True, text=True, cwd=ROOT
    )


def _trial(missed, post, unc, high):
    return rv.RuleParams(high_score=high), {"total/missed": missed, "total/post_fa_rate": post,
                                            "total/uncertain_rate": unc}


def test_select_best_respects_guard():
    trials = [_trial(2, 0.0, 0.0, 3), _trial(1, 0.2, 0.5, 6), _trial(0, 0.2, 0.1, 10)]
    best, _ = rv.select_best(trials)
    assert best.high_score == 10


def test_select_best_none_qualify():
    with pytest.raises(ValueError):
        rv.select_best([_trial(3, 0.0, 0.0, 3)])


def test_dev_run_prints_totals(lam_path, tmp_path):
    r = _run("--results-dir", str(tmp_path))
    assert r.returncode == 0, r.stderr
    assert "front FA 0/29" in r.stdout and "front FA 11/31" in r.stdout and "front FA 20/32" in r.stdout
    out = json.loads((tmp_path / "loro3-v1" / "rule-v1.json").read_text(encoding="utf-8"))
    assert {"params", "summary", "rows"} <= set(out)
