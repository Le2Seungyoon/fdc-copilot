import json
import urllib.request

import pytest

from fdc_copilot.agent.backend import (
    BackendHTTPError,
    GeminiBackend,
    OllamaBackend,
    ToolCall,
    make_backend,
)


def test_ollama_payload_and_tool_calls():
    sent = {}

    def post(url, payload, headers=None):
        sent.update(url=url, payload=payload)
        return {"message": {"content": "", "tool_calls": [
            {"function": {"name": "top_deviations", "arguments": "{\"k\": 3}"}}]}}

    reply = OllamaBackend("qwen3:8b", post=post).chat([{"role": "user", "content": "hi"}], [])
    assert reply.tool_calls == [ToolCall("top_deviations", {"k": 3})]
    p = sent["payload"]
    assert p["stream"] is False and p["think"] is True and p["options"]["temperature"] == 0.2
    assert p["options"]["num_ctx"] == 8192  # the 4096 default truncates prompt + tool results + thinking
    assert sent["url"].endswith("/api/chat")


def test_gemini_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiBackend("gemini-2.5-flash")


def test_gemini_converts_messages_and_retries():
    calls, slept = [], []

    def post(url, payload, headers=None):
        calls.append((url, payload, headers))
        if len(calls) == 1:
            raise BackendHTTPError(429, "rate limited")
        return {"candidates": [{"content": {"parts": [
            {"functionCall": {"name": "loop_match", "args": {"k": 3}}}]}}]}

    b = GeminiBackend("gemini-2.5-flash", api_key="SECRET", post=post, sleep=slept.append)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "loop_match", "arguments": {}}}]},
        {"role": "tool", "tool_name": "loop_match", "content": json.dumps({"top_sensors": ["Pressure"]})},
    ]
    tools = [{"type": "function", "function": {"name": "loop_match", "description": "d",
                                               "parameters": {"type": "object", "properties": {}}}}]
    reply = b.chat(messages, tools)
    assert reply.tool_calls == [ToolCall("loop_match", {"k": 3})]
    assert slept == [2]
    url, body, headers = calls[-1]
    assert "SECRET" not in url and headers["x-goog-api-key"] == "SECRET"
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    parts = [p for c in body["contents"] for p in c["parts"]]
    assert any("functionResponse" in p for p in parts) and any("functionCall" in p for p in parts)
    assert body["tools"][0]["functionDeclarations"][0]["name"] == "loop_match"


def test_make_backend_parses_spec():
    assert make_backend("ollama:qwen3:8b").model == "qwen3:8b"
    with pytest.raises(ValueError):
        make_backend("x:y")


def _ollama_up() -> bool:
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2)
        return True
    except OSError:
        return False


@pytest.mark.live
@pytest.mark.skipif(not _ollama_up(), reason="Ollama server not running")
def test_ollama_live_smoke():
    reply = OllamaBackend("qwen3:8b").chat([{"role": "user", "content": "Reply with OK"}], [])
    assert reply.content.strip()


def test_gemini_switches_model_when_daily_quota_is_out():
    seen = []

    def post(url, payload, headers=None):
        seen.append(url.split("/models/")[1].split(":")[0])
        if len(seen) == 1:
            raise BackendHTTPError(429, '{"error": {"message": "You exceeded your current quota"}}')
        return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    b = GeminiBackend("gemini-2.5-flash,gemini-2.5-flash-lite", api_key="k", post=post, sleep=lambda s: None)
    assert b.chat([{"role": "user", "content": "x"}], []).content == "ok"
    assert seen == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
    assert b.model == "gemini-2.5-flash-lite"
    assert b.describe()["models"] == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]


def test_gemini_skips_unavailable_model():
    seen = []

    def post(url, payload, headers=None):
        seen.append(url.split("/models/")[1].split(":")[0])
        if len(seen) == 1:
            raise BackendHTTPError(404, "model is no longer available to new users")
        return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    b = GeminiBackend("a,b", api_key="k", post=post, sleep=lambda s: None)
    assert b.chat([{"role": "user", "content": "x"}], []).content == "ok" and seen == ["a", "b"]
