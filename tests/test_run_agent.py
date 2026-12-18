import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_test_split_requires_frozen():
    r = subprocess.run([sys.executable, "scripts/run_agent.py", "--backend", "ollama:qwen3:8b", "--split", "test"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 2 and "--frozen" in r.stderr
