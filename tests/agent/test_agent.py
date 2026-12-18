import json

from fdc_copilot.agent.agent import AgentVerifier
from fdc_copilot.agent.backend import Reply, ScriptedBackend, ToolCall


def _final(label="False", families=(), evidence=("rescore_recent: score_recent dropped",)):
    return Reply(json.dumps({"label": label, "confidence": 0.7, "families": list(families),
                             "evidence": list(evidence)}))


def _agent(replies, **kw):
    return AgentVerifier(ScriptedBackend(replies), **kw)


def test_tool_then_verdict_sets_layer_from_tools(ctx):
    w = ctx.candidates()[0]
    agent = _agent([Reply("", [ToolCall("rescore_recent", {"n": 10})]), _final()])
    run = agent.run(ctx, w)
    assert run.verdict.label == "False" and run.verdict.layer == "L2"
    assert run.llm_calls == 2 and run.steps[0]["tool"] == "rescore_recent"
    assert agent.backend.calls[1][-1]["role"] == "tool"


def test_no_tools_is_l1(ctx):
    run = _agent([_final("True", evidence=["detection_summary: score high"])]).run(ctx, ctx.candidates()[0])
    assert run.verdict.layer == "L1" and run.verdict.label == "True"


def test_unparseable_then_repaired(ctx):
    run = _agent([Reply("not json"), _final()]).run(ctx, ctx.candidates()[0])
    assert run.fallback is None and run.llm_calls == 2 and run.verdict.label == "False"


def test_unparseable_twice_is_uncertain(ctx):
    run = _agent([Reply("x"), Reply("y")]).run(ctx, ctx.candidates()[0])
    assert run.verdict.label == "Uncertain" and run.verdict.confidence == 0 and run.fallback == "parse"


def test_max_steps_is_uncertain(ctx):
    call = Reply("", [ToolCall("top_deviations", {})])
    run = _agent([call, call, call], max_steps=2).run(ctx, ctx.candidates()[0])
    assert run.verdict.label == "Uncertain" and run.fallback == "max_steps"


def test_records_ungrounded_numbers(ctx):
    run = _agent([_final(evidence=["detection_summary: score 999.5"])]).run(ctx, ctx.candidates()[0])
    assert "999.5" in run.ungrounded


def test_bad_family_dropped(ctx):
    run = _agent([_final("True", families=["Etch", "TCP"])]).run(ctx, ctx.candidates()[0])
    assert run.verdict.families == ["TCP"]


def test_fenced_json_is_parsed(ctx):
    text = "Here:\n```json\n" + _final().content + "\n```"
    assert _agent([Reply(text)]).run(ctx, ctx.candidates()[0]).verdict.label == "False"


def test_call_returns_verdict(ctx):
    v = _agent([_final()])(ctx, ctx.candidates()[0])
    assert v.label == "False"


def test_backend_error_is_uncertain(ctx):
    class Broken:
        name = model = "broken"

        def chat(self, messages, tools):
            raise TimeoutError("read timed out")

    run = AgentVerifier(Broken()).run(ctx, ctx.candidates()[0])
    assert run.verdict.label == "Uncertain" and run.fallback == "backend_error"
    assert "TimeoutError" in run.verdict.evidence[0]
