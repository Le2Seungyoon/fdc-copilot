import json

import pytest

from fdc_copilot.agent.backend import Reply, ScriptedBackend
from fdc_copilot.agent.weave_eval import VerifierModel, agent_extra_metrics, alarm_scorer, evaluate_model
from fdc_copilot.evaluation.verification import run_verification
from fdc_copilot.verify.rules import load_rule_params, rule_verify


@pytest.fixture(autouse=True)
def _no_weave(monkeypatch):
    monkeypatch.setenv("WEAVE_DISABLED", "true")
    monkeypatch.setenv("WEAVE_PARALLELISM", "1")


def test_scorer_counts_kept_false_alarm(ctx):
    s = alarm_scorer({ctx.fold.name: ctx})
    f, cands = ctx.fold.name, ctx.candidates()
    normal = next(w for w in cands if ctx.run[ctx.index(w)].fault is None)
    fault = next(w for w in cands if ctx.run[ctx.index(w)].fault is not None)
    assert s.score({"label": "Uncertain"}, f, normal)["false_alarm_kept"] is True
    assert s.score({"label": "False"}, f, fault)["fault_missed"] is True
    assert s.score({"label": "True"}, f, fault)["fault_missed"] is False


def test_rule_model_matches_run_verification(ws, ctx):
    [got] = evaluate_model(VerifierModel(kind="rule"), {ctx.fold.name: ctx}, "test-rule")
    p = load_rule_params()
    [want] = run_verification(lambda c, w: rule_verify(c, w, p), ws, [ctx.fold])
    assert (got.post_fa, got.missed, got.n_uncertain) == (want.post_fa, want.missed, want.n_uncertain)


def test_agent_model_with_scripted_backend(ctx):
    final = json.dumps({"label": "False", "confidence": 0.5, "families": [], "evidence": ["x: y"]})
    model = VerifierModel(kind="agent", backend="scripted")
    model.set_backend_factory(lambda: ScriptedBackend([Reply(final)] * 100))
    [r] = evaluate_model(model, {ctx.fold.name: ctx}, "test-agent")
    assert r.missed == r.detected_faults
    assert agent_extra_metrics(model)["total/llm_calls_per_wafer"] == 1
