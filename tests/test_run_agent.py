import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_test_split_requires_frozen():
    r = subprocess.run([sys.executable, "scripts/run_agent.py", "--backend", "ollama:qwen3:8b", "--split", "test"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 2 and "--frozen" in r.stderr


def test_refuses_to_overwrite_a_recorded_repeat():
    p = ROOT / "results" / "verdicts" / "dev" / "agent-zz-test-v1-r1.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("{}", encoding="utf-8")
    try:
        r = subprocess.run([sys.executable, "scripts/run_agent.py", "--backend", "ollama:zz-test", "--repeats", "1"],
                           capture_output=True, text=True, cwd=ROOT, timeout=60)
        assert r.returncode == 2 and "--start-repeat" in r.stderr
    finally:
        p.unlink()
