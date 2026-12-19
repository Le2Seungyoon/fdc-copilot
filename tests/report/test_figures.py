import subprocess
import sys
from pathlib import Path

from fdc_copilot.report.figures import plot_stages, stage_table

ROOT = Path(__file__).resolve().parents[2]


def _m(fa, missed):
    return {"total/post_fa_rate": fa, "total/missed": missed}


def test_stage_table_band():
    rows = stage_table(_m(0.58, 0), _m(0.5, 1), _m(0.18, 1), [_m(0.1, 0), _m(0.2, 1), _m(0.15, 0)])
    assert [r["stage"] for r in rows] == ["탐지기만", "A 적응형 PCA", "B 규칙 검증", "C agent"]
    c = rows[-1]
    assert abs(c["fa_rate"] - 0.15) < 1e-9 and c["fa_lo"] == 0.1 and c["fa_hi"] == 0.2
    assert c["missed"] == 1 / 3 and c["missed_hi"] == 1
    assert rows[0]["fa_lo"] == rows[0]["fa_hi"] == 0.58


def test_plot_writes_png(tmp_path):
    rows = stage_table(_m(0.58, 0), _m(0.5, 1), _m(0.18, 1), [_m(0.1, 0), _m(0.2, 1)])
    p = tmp_path / "s.png"
    plot_stages(rows, p)
    assert p.stat().st_size > 1000


def test_make_figures_missing_inputs_exit_2():
    r = subprocess.run([sys.executable, "scripts/make_figures.py", "--agent-prefix", "nope"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 2 and "run_agent.py" in r.stderr
