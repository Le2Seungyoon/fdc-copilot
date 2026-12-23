"""Chat backends behind one protocol: local Ollama or the Gemini REST API.

Messages use the Ollama/OpenAI shape: {"role", "content", "tool_calls"?, "tool_name"?}.
"""

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class ToolCall:
    name: str
    args: dict


@dataclass
class Reply:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: list | None = None  # provider-native parts to send back unchanged (Gemini); None for Ollama


class ChatBackend(Protocol):
    name: str
    model: str

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply: ...

    def describe(self) -> dict: ...


class BackendHTTPError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status


Post = Callable[..., dict]


def http_post(url: str, payload: dict, headers: dict | None = None, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise BackendHTTPError(e.code, e.read().decode(errors="replace")) from None


def http_get(url: str, timeout: float = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _args(raw) -> dict:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            return {"_raw": raw}
    return raw if isinstance(raw, dict) else {}


class OllamaBackend:
    def __init__(self, model: str, host: str = "http://localhost:11434", temperature: float = 0.2,
                 think: bool = True, num_ctx: int = 8192, post: Post | None = None,
                 get: Callable[[str], dict] | None = None):
        self.model = model
        self.name = f"ollama:{model}"
        self.host = host.rstrip("/")
        self.temperature = temperature
        self.num_ctx = num_ctx  # Ollama defaults to 4096, too short for prompt + tool results + thinking
        self.think = think  # without thinking, qwen3 answers from the first message and skips the tools
        self._post = post or http_post
        self._get = get or http_get

    def describe(self) -> dict:
        """Run-config record: the tag can move, the digest pins the weights."""
        try:
            tags = self._get(f"{self.host}/api/tags").get("models", [])
            digest = next((m["digest"] for m in tags if m.get("name") == self.model), "unknown")
        except (OSError, ValueError, KeyError):
            digest = "unknown"
        return {"backend": self.name, "model": self.model, "digest": digest, "think": self.think,
                "temperature": self.temperature, "num_ctx": self.num_ctx}

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        payload = {"model": self.model, "messages": messages, "tools": tools, "stream": False,
                   "think": self.think, "options": {"temperature": self.temperature, "num_ctx": self.num_ctx}}
        msg = self._post(f"{self.host}/api/chat", payload).get("message", {})
        calls = [ToolCall(c["function"]["name"], _args(c["function"].get("arguments")))
                 for c in msg.get("tool_calls") or []]
        return Reply(msg.get("content") or "", calls)


def _gemini_decl(fn: dict) -> dict:
    """Gemini rejects OBJECT parameters with no properties: drop `parameters` for argument-less tools."""
    if not (fn.get("parameters") or {}).get("properties"):
        return {k: v for k, v in fn.items() if k != "parameters"}
    return fn


class GeminiBackend:
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    RETRY_STATUS = (429, 503)

    def __init__(self, model: str, api_key: str | None = None, post: Post | None = None,
                 sleep: Callable[[float], None] = time.sleep, temperature: float = 0.2, max_retries: int = 5):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("set GEMINI_API_KEY in the environment to use a gemini: backend")
        self.models = [m.strip() for m in model.split(",") if m.strip()]  # fallback chain on daily-quota 429
        self.model = self.models[0]
        self.name = f"gemini:{model}"
        self._key = key
        self._post = post or http_post
        self._sleep = sleep
        self.temperature = temperature
        self.max_retries = max_retries

    @staticmethod
    def to_request(messages: list[dict], tools: list[dict], temperature: float) -> dict:
        body: dict = {"contents": [], "generationConfig": {"temperature": temperature}}
        for m in messages:
            role = m["role"]
            if role == "system":
                body["systemInstruction"] = {"parts": [{"text": m["content"]}]}
            elif role == "user":
                body["contents"].append({"role": "user", "parts": [{"text": m["content"]}]})
            elif role == "assistant" and m.get("raw"):
                body["contents"].append({"role": "model", "parts": m["raw"]})
            elif role == "assistant":
                parts = [{"text": m["content"]}] if m.get("content") else []
                parts += [{"functionCall": {"name": c["function"]["name"],
                                            "args": _args(c["function"].get("arguments"))}}
                          for c in m.get("tool_calls") or []]
                body["contents"].append({"role": "model", "parts": parts or [{"text": ""}]})
            elif role == "tool":
                try:
                    resp = json.loads(m["content"])
                except json.JSONDecodeError:
                    resp = {"text": m["content"]}
                if not isinstance(resp, dict):
                    resp = {"result": resp}
                body["contents"].append({"role": "user", "parts": [
                    {"functionResponse": {"name": m.get("tool_name", "tool"), "response": resp}}]})
        if tools:
            body["tools"] = [{"functionDeclarations": [_gemini_decl(t["function"]) for t in tools]}]
        return body

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        body = self.to_request(messages, tools, self.temperature)
        attempt = 0
        while True:
            try:
                out = self._post(self.URL.format(model=self.model), body, headers={"x-goog-api-key": self._key})
                break
            except BackendHTTPError as e:
                unavailable = e.status == 404 or (e.status == 429 and "current quota" in str(e))
                if unavailable and self.model != self.models[-1]:
                    self.model = self.models[self.models.index(self.model) + 1]  # quota out or model gone
                    attempt = 0
                    continue
                if e.status not in self.RETRY_STATUS or attempt >= self.max_retries:
                    raise
                attempt += 1
                self._sleep(2**attempt)
        parts = (out.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
        calls = [ToolCall(p["functionCall"]["name"], _args(p["functionCall"].get("args")))
                 for p in parts if "functionCall" in p]
        return Reply(text, calls, raw=parts if calls else None)

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model, "models": self.models, "temperature": self.temperature}


class ScriptedBackend:
    """Test double: returns the given replies in order and records the messages it saw."""

    def __init__(self, replies: list[Reply]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []
        self.model = "scripted"
        self.name = "scripted"

    def chat(self, messages: list[dict], tools: list[dict]) -> Reply:
        self.calls.append([dict(m) for m in messages])
        return self.replies.pop(0)

    def describe(self) -> dict:
        return {"backend": self.name, "model": self.model}


def make_backend(spec: str) -> ChatBackend:
    kind, _, model = spec.partition(":")
    if kind == "ollama" and model:
        return OllamaBackend(model)
    if kind == "gemini" and model:
        return GeminiBackend(model)
    raise ValueError(f"backend spec must be ollama:<model> or gemini:<model>, got {spec!r}")
