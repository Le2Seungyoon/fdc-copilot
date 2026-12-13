from fdc_copilot.analysis.challenge import family_responders, response_table
from fdc_copilot.data.lam import load_lam


def test_response_table_shape(lam_path):
    rows = response_table(load_lam(lam_path))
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
    assert "--runs 29,31" in text and "l33" not in text
