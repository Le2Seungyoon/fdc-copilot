from fdc_copilot.analysis.challenge import family_responders, response_table, top1_cause_hits
from fdc_copilot.data.lam import load_lam


def test_response_table_shape(lam_path):
    rows = response_table(load_lam(lam_path), runs=("29", "31", "33"))
    assert len(rows) == 21 and all(len(r["top_z"]) == 3 for r in rows)


def test_family_patterns(lam_path):
    fr = family_responders(response_table(load_lam(lam_path)))
    flow_pr = fr["Cl2"] + fr["BCl3"] + fr["Pr"]
    assert {"Vat Valve", "Pressure"} & {v for v, _ in flow_pr.most_common(2)}
    assert {"TCP Tuner", "TCP Load", "RF Load"} & {v for v, _ in fr["TCP"].most_common(2)}
    # RF faults have no clean signature: RF Load responds, but so do Pressure and Vat Valve,
    # so RF overlaps with flow/pressure faults (the agent must treat this as ambiguous).
    assert fr["RF"]["RF Load"] >= 2 and fr["RF"]["Pressure"] + fr["RF"]["Vat Valve"] >= 2


def test_dev_table_excludes_test_run(lam_path):
    rows = response_table(load_lam(lam_path), runs=("29", "31"))
    assert len(rows) == 15 and not any(r["wafer"].startswith("l33") for r in rows)


def test_dev_doc_generated_from_dev_runs():
    from fdc_copilot.config import ROOT

    text = (ROOT / "docs" / "analysis" / "fault_responses_dev.md").read_text(encoding="utf-8")
    assert "개발 회차(29·31) fault만" in text and "l33" not in text


def test_response_defaults_exclude_test_run(lam_path):
    ws = load_lam(lam_path)
    assert not any(r["wafer"].startswith("l33") for r in response_table(ws))
    assert sum(top1_cause_hits(ws).values()) == 6  # dev faults only: He Chuck and BCl3 -5, x3 kinds


def test_all_runs_report_lives_outside_agent_paths():
    from fdc_copilot.config import ROOT

    assert not (ROOT / "docs" / "analysis" / "fault_responses.md").exists()
    text = (ROOT / "docs" / "analysis" / "test_run_visible" / "fault_responses_all_runs.md").read_text(encoding="utf-8")
    assert "시험 회차(33) 포함" in text
