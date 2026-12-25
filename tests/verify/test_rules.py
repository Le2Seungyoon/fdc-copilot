from fdc_copilot.verify.rules import RuleParams, rule_verify
from fdc_copilot.verify.tools import TOOLS_L1, TOOLS_L2, TOOLS_L3

TOOL_NAMES = tuple(t.__name__ for t in TOOLS_L1 + TOOLS_L2 + TOOLS_L3)


def test_high_score_fault_ends_at_l1(ctx):
    top = max(ctx.candidates(), key=lambda w: ctx.score[ctx.index(w)])
    v = rule_verify(ctx, top)
    assert v.label == "True" and v.layer == "L1"


def test_copied_recent_wafers_read_as_drift(fresh_ctx):
    p = RuleParams()
    w = next(w for w in fresh_ctx.candidates() if fresh_ctx.score[fresh_ctx.index(w)] < p.high_score)
    i = fresh_ctx.index(w)
    fresh_ctx.X_run[max(0, i - p.recent_n) : i] = fresh_ctx.X_run[i]  # clip like the tool does
    v = rule_verify(fresh_ctx, w, p)
    assert v.label == "False" and v.layer == "L2"


def test_evidence_cites_tools(ctx):
    for w in ctx.candidates():
        v = rule_verify(ctx, w)
        assert v.evidence and all(e.startswith(TOOL_NAMES) for e in v.evidence)
