import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(*args):
    return subprocess.run(
        [sys.executable, "scripts/run_detectors.py", *args], capture_output=True, text=True, cwd=ROOT
    )


def test_test_split_requires_frozen():
    r = _run("--split", "test")
    assert r.returncode == 2 and "--frozen" in r.stderr


def test_dev_run_prints_floor_and_recenter(lam_path):
    r = _run("--detectors", "univariate-zscore,pca-recenter")
    assert r.returncode == 0, r.stderr
    assert "univariate-zscore" in r.stdout and "pca-recenter" in r.stdout
    assert "FA 5/29" in r.stdout and "FA 30/31" in r.stdout
