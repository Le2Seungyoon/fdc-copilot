import json
import subprocess
import sys
from pathlib import Path

from fdc_copilot.report.monitor import export_monitor, render_html

ROOT = Path(__file__).resolve().parents[2]


def _rule_file(tmp_path, ctx, drop=None):
    rows = [{"fold": ctx.fold.name, "wafer": w, "label": "False", "layer": "L2", "families": [],
             "evidence": ["rescore_recent: score_recent 0.5"]} for w in ctx.candidates() if w != drop]
    p = tmp_path / "rule.json"
    p.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    return p


def test_export_has_every_run_wafer_and_no_labels(tmp_path, ctx):
    data = export_monitor({ctx.fold.name: ctx}, {"rule-v1": _rule_file(tmp_path, ctx)})
    [fold] = data["folds"]
    assert len(fold["wafers"]) == len(ctx.run)
    text = json.dumps(data, ensure_ascii=False)
    assert '"fault"' not in text
    assert not any(w.fault in text for w in ctx.run if w.fault)


def test_alarm_without_verdict_is_none(tmp_path, ctx):
    drop = ctx.candidates()[0]
    data = export_monitor({ctx.fold.name: ctx}, {"rule-v1": _rule_file(tmp_path, ctx, drop)})
    w = next(w for w in data["folds"][0]["wafers"] if w["name"] == drop)
    assert w["alarm"] is True and w["verdicts"]["rule-v1"] is None


def test_html_escapes_script_close():
    data = {"folds": [{"fold": "f", "run": "29", "limit": 1.0, "wafers": [
        {"name": "x", "order": 1, "calib": False, "score": 2.0, "alarm": True, "top": [],
         "verdicts": {"rule-v1": {"label": "True", "layer": "L1", "families": [],
                                  "evidence": ["</script><b>x"], "tools": []}}}]}],
            "verifiers": ["rule-v1"]}
    html = render_html(data)
    assert "</script><b>" not in html and r"\u003c/script" in html


def test_build_monitor_missing_file_exits_2():
    r = subprocess.run([sys.executable, "scripts/build_monitor.py", "--agent-file", "nope.json"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 2 and "run_agent.py" in r.stderr


def test_template_tolerates_null_families():
    from fdc_copilot.report.monitor import TEMPLATE

    assert "(v.families || [])" in TEMPLATE.read_text(encoding="utf-8")
