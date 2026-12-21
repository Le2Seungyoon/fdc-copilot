"""Regression tests for the final-review findings (Plans 3-5)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from fdc_copilot.agent.agent import AgentVerifier
from fdc_copilot.agent.backend import GeminiBackend, OllamaBackend, Reply, ScriptedBackend
from fdc_copilot.agent.toolspec import TOOL_SPECS, trace_inputs
from fdc_copilot.agent.weave_eval import VerifierModel, agent_extra_metrics, evaluate_model

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _no_weave(monkeypatch):
    monkeypatch.setenv("WEAVE_DISABLED", "true")


# Important 1: no labels or future wafers in Weave trace inputs
def test_trace_inputs_hide_run_context(ctx):
    faults = {w.fault for w in ctx.run if w.fault}
    out = trace_inputs({"ctx": ctx, "wafer": ctx.candidates()[0], "k": 3})
    text = json.dumps(out)
    assert not any(f in text for f in faults)
    assert out["ctx"] == {"fold": ctx.fold.name, "target_run": ctx.fold.target_run}
    assert out["wafer"] == ctx.candidates()[0] and out["k"] == 3


def test_traced_ops_use_trace_inputs():
    from fdc_copilot.agent import toolspec

    assert all(op.postprocess_inputs is trace_inputs for op in toolspec._OPS.values())
    assert AgentVerifier.run.postprocess_inputs is trace_inputs


# Important 2: backend outages are counted, not reported as results
class _Broken:
    name = model = "broken"

    def chat(self, messages, tools):
        raise ConnectionError("refused")


def test_backend_errors_counted(ctx):
    model = VerifierModel(kind="agent", backend="broken")
    model.set_backend_factory(_Broken)
    evaluate_model(model, {ctx.fold.name: ctx}, "t", limit=3)
    m = agent_extra_metrics(model)
    assert m["total/backend_error_count"] == 3


# Minor 5 (re-graded Important): an unexpected predict exception becomes Uncertain, not a lost repeat
def test_predict_exception_becomes_uncertain(ctx, monkeypatch):
    model = VerifierModel(kind="agent", backend="x")
    model.set_backend_factory(lambda: ScriptedBackend([Reply("{}")] * 10))
    monkeypatch.setattr(AgentVerifier, "run", lambda self, c, w: 1 / 0)
    [r] = evaluate_model(model, {ctx.fold.name: ctx}, "t", limit=2)
    assert r.n_uncertain == 2
    assert agent_extra_metrics(model)["total/error_count"] == 2


# Important 3: Gemini rejects empty object parameters and needs thoughtSignature echoed
def test_gemini_omits_empty_parameters_and_keeps_signature():
    calls = []

    def post(url, payload, headers=None):
        calls.append(payload)
        return {"candidates": [{"content": {"parts": [
            {"functionCall": {"name": "detection_summary", "args": {}}, "thoughtSignature": "SIG"}]}}]}

    b = GeminiBackend("gemini-2.5-flash", api_key="k", post=post)
    reply = b.chat([{"role": "user", "content": "go"}], TOOL_SPECS)
    decls = {d["name"]: d for d in calls[0]["tools"][0]["functionDeclarations"]}
    assert "parameters" not in decls["detection_summary"]
    assert "parameters" in decls["top_deviations"]
    assert reply.raw is not None
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "detection_summary",
                                                                              "arguments": {}}}],
             "raw": reply.raw},
            {"role": "tool", "tool_name": "detection_summary", "content": "{}"}]
    b.chat(msgs, TOOL_SPECS)
    parts = [p for c in calls[1]["contents"] for p in c["parts"]]
    assert any(p.get("thoughtSignature") == "SIG" for p in parts)


def test_ollama_reply_has_no_raw():
    post = lambda url, payload, headers=None: {"message": {"content": "hi"}}  # noqa: E731
    assert OllamaBackend("m", post=post).chat([], []).raw is None


# Important 6: model version and generation settings in the run config
def test_ollama_describe_has_digest_and_settings():
    b = OllamaBackend("qwen3:8b", get=lambda url: {"models": [{"name": "qwen3:8b", "digest": "500a1f067a9f"}]})
    d = b.describe()
    assert d == {"backend": "ollama:qwen3:8b", "model": "qwen3:8b", "digest": "500a1f067a9f",
                 "think": True, "temperature": 0.2, "num_ctx": 8192}


def _run_agent(*args):
    return subprocess.run([sys.executable, "scripts/run_agent.py", *args], capture_output=True, text=True,
                          cwd=ROOT)


# Important 4: the test split runs only the frozen agent config
def test_frozen_test_needs_agent_config(tmp_path):
    r = _run_agent("--split", "test", "--frozen", "--agent-config", str(tmp_path / "none.yaml"))
    assert r.returncode == 2 and "none.yaml" in r.stderr


def test_frozen_rejects_overrides(tmp_path):
    cfg = tmp_path / "agent_c.yaml"
    cfg.write_text("backend: ollama:qwen3:8b\nprompt_version: v1\nmax_steps: 10\n", encoding="utf-8")
    r = _run_agent("--split", "test", "--frozen", "--agent-config", str(cfg), "--prompt", "v2")
    assert r.returncode == 2 and "frozen" in r.stderr


# Important 5: one-fold runs are never logged as leaderboard candidates
def test_fold_with_wandb_rejected():
    r = _run_agent("--backend", "ollama:qwen3:8b", "--fold", "31->29", "--wandb")
    assert r.returncode == 2 and "--fold" in r.stderr


def test_weave_dataset_rows_carry_no_labels(ctx):
    from fdc_copilot.agent.weave_eval import candidate_rows

    rows = candidate_rows({ctx.fold.name: ctx})
    assert rows and all(set(r) == {"fold", "wafer"} for r in rows)
