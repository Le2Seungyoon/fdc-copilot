from fdc_copilot.agent.toolspec import TOOL_LAYER, TOOL_SPECS, call_tool
from fdc_copilot.verify.tools import TOOLS_L1, TOOLS_L2, TOOLS_L3

NAMES = {t.__name__ for t in TOOLS_L1 + TOOLS_L2 + TOOLS_L3}


def test_every_tool_has_spec_and_layer():
    assert {s["function"]["name"] for s in TOOL_SPECS} == set(TOOL_LAYER) == NAMES
    assert len(NAMES) == 8


def test_call_tool_binds_wafer(ctx):
    w, other = ctx.candidates()[0], ctx.candidates()[-1]
    assert call_tool(ctx, w, "detection_summary", {"wafer": other})["wafer"] == w


def test_unknown_tool_and_bad_args_return_error(ctx):
    w = ctx.candidates()[0]
    assert "error" in call_tool(ctx, w, "no_such", {})
    assert "error" in call_tool(ctx, w, "top_deviations", {"k": "many"})
    assert "error" in call_tool(ctx, w, "top_deviations", {"bogus": 1})


def test_n_is_clipped(ctx):
    w = ctx.candidates()[-1]
    assert call_tool(ctx, w, "recent_context", {"n": 500})["n_recent"] <= 20


def test_knowledge_lookup_takes_topic(ctx):
    out = call_tool(ctx, ctx.candidates()[0], "knowledge_lookup", {"topic": "TCP"})
    assert "TCP" in out["text"]
