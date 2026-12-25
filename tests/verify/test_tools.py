import json

import pytest

from fdc_copilot.data.lam import SENSORS
from fdc_copilot.verify.tools import (
    TOOLS_L1,
    TOOLS_L2,
    detection_summary,
    recent_context,
    rescore_recent,
    top_deviations,
)


def test_detection_summary_matches_front_score(ctx):
    for w in ctx.candidates():
        out = detection_summary(ctx, w)
        assert out["score"] == pytest.approx(ctx.score[ctx.index(w)], abs=1e-3)
        assert out["alarm"] is True


def test_top_deviations_sorted_and_named(ctx):
    out = top_deviations(ctx, ctx.candidates()[0])
    z = [s["abs_z"] for s in out["sensors"]]
    assert len(z) == 5 and z == sorted(z, reverse=True)
    for s in out["sensors"]:
        assert s["sensor"] in SENSORS and s["feature"].startswith(s["sensor"] + "|")


def test_recent_ignores_later_wafers(fresh_ctx):
    w = fresh_ctx.candidates()[2]
    before = (recent_context(fresh_ctx, w), rescore_recent(fresh_ctx, w))
    fresh_ctx.X_run[fresh_ctx.index(w) + 1 :] += 1000
    assert (recent_context(fresh_ctx, w), rescore_recent(fresh_ctx, w)) == before


def test_rescore_zero_when_recent_are_copies(fresh_ctx):
    w = fresh_ctx.candidates()[0]
    i = fresh_ctx.index(w)
    fresh_ctx.X_run[max(0, i - 10) : i] = fresh_ctx.X_run[i]  # clip like the tool does
    assert rescore_recent(fresh_ctx, w)["score_recent"] < 1e-6
    recent_context(fresh_ctx, w)  # must not raise on zero vectors


def test_first_wafer_has_no_recent(ctx):
    with pytest.raises(ValueError):
        recent_context(ctx, ctx.run[0].name)


def test_tool_outputs_have_no_labels(ctx):
    faults = {w.fault for w in ctx.run if w.fault}
    for w in ctx.candidates():
        for tool in TOOLS_L1 + TOOLS_L2:
            text = json.dumps(tool(ctx, w))
            assert '"fault"' not in text
            assert not any(f in text for f in faults), (tool.__name__, w)


def test_no_tool_leaks_labels_on_any_fold(all_ctxs):
    from fdc_copilot.agent.toolspec import TOOL_LAYER, call_tool

    for c in all_ctxs:
        faults = {w.fault for w in c.run if w.fault}  # family names are tool vocabulary (loop_match), not labels
        for w in c.candidates():
            for name in TOOL_LAYER:
                if name == "knowledge_lookup":
                    continue
                text = json.dumps(call_tool(c, w, name, {}))
                assert '"fault"' not in text and not any(f in text for f in faults), (c.fold.name, w, name)
