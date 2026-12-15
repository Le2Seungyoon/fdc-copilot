import json

from fdc_copilot.verify.tools import knowledge_lookup, loop_match, match_signatures, sensor_contributions


def test_pressure_pattern_matches_pressure_group():
    top = match_signatures(["Vat Valve", "Pressure", "RF Load"])[0]
    assert top["group"] == "pressure-flow" and top["score"] == 1.0
    assert top["families"] == ["Pr", "Cl2", "BCl3"]


def test_tcp_pattern():
    top = match_signatures(["Endpt A", "RF Load", "TCP Tuner"])[0]
    assert top["group"] == "TCP" and top["score"] == 1.0


def test_he_single_sensor():
    top = match_signatures(["He Press", "Endpt A", "Pressure"])[0]
    assert top["group"] == "He" and top["score"] == 1.0


def test_contribution_shares_sum_below_one(ctx):
    out = sensor_contributions(ctx, ctx.candidates()[0])
    for kind in ("spe", "t2"):
        shares = [s["share"] for s in out[kind]]
        assert all(0 < s <= 1 for s in shares)
        assert shares == sorted(shares, reverse=True)
        assert sum(shares) <= 1 + 1e-9


def test_knowledge_lookup_finds_tcp_section():
    assert "TCP 정합" in knowledge_lookup("TCP")["text"]
    miss = knowledge_lookup("없는주제")
    assert miss["text"] is None and miss["available"]


def test_l3_outputs_have_no_labels(ctx):
    faults = {w.fault for w in ctx.run if w.fault}
    for w in ctx.candidates():
        for tool in (sensor_contributions, loop_match):
            text = json.dumps(tool(ctx, w))
            assert '"fault"' not in text and not any(f in text for f in faults)
