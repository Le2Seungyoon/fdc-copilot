"""Agent C: an LLM that picks verification tools for one alarmed wafer and returns a Verdict."""

import json
import re
from dataclasses import dataclass, field

import weave

from fdc_copilot.agent.backend import ChatBackend
from fdc_copilot.agent.grounding import ungrounded
from fdc_copilot.agent.prompts import PROMPTS, REPAIR
from fdc_copilot.agent.toolspec import TOOL_LAYER, TOOL_SPECS, call_tool, trace_inputs
from fdc_copilot.data.lam import FAMILY_VARIABLE
from fdc_copilot.verify.context import RunContext
from fdc_copilot.verify.tools import detection_summary
from fdc_copilot.verify.verdict import LAYERS, Verdict

_FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)


def _json_block(text: str) -> dict:
    m = _FENCE.search(text)
    if m:
        text = m.group(1)
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise ValueError("no JSON object in the reply")


def parse_verdict(text: str, wafer: str, layer: str) -> Verdict:
    obj = _json_block(text)
    fams = [f for f in obj.get("families") or [] if f in FAMILY_VARIABLE]
    ev = obj.get("evidence") or []
    ev = [str(e) for e in (ev if isinstance(ev, list) else [ev])]
    try:
        conf = min(max(float(obj.get("confidence", 0.5)), 0.0), 1.0)
    except (TypeError, ValueError):
        conf = 0.5
    return Verdict(wafer, str(obj.get("label")), conf, fams, ev, layer)


@dataclass
class AgentRun:
    verdict: Verdict
    steps: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    ungrounded: list[str] = field(default_factory=list)
    fallback: str | None = None
    model: str = ""  # the model that gave the verdict (a Gemini chain may switch on daily quota)

    def to_dict(self) -> dict:
        return {"verdict": self.verdict.to_dict(), "steps": self.steps, "llm_calls": self.llm_calls,
                "ungrounded": self.ungrounded, "fallback": self.fallback, "model": self.model}


class AgentVerifier:
    def __init__(self, backend: ChatBackend, prompt_version: str = "v1", max_steps: int = 10):
        self.backend = backend
        self.prompt_version = prompt_version
        self.max_steps = max_steps

    @staticmethod
    def _layer(steps: list[dict]) -> str:
        layers = [TOOL_LAYER[s["tool"]] for s in steps if s["tool"] in TOOL_LAYER]
        return max(layers, key=LAYERS.index) if layers else "L1"

    @weave.op(postprocess_inputs=trace_inputs)
    def run(self, ctx: RunContext, wafer: str) -> AgentRun:
        first = detection_summary(ctx, wafer)
        messages = [
            {"role": "system", "content": PROMPTS[self.prompt_version]},
            {"role": "user", "content": f"Alarm candidate {wafer}. detection_summary: {json.dumps(first)}"},
        ]
        steps: list[dict] = []
        calls = 0
        repaired = False
        while True:
            if calls >= self.max_steps:
                return self._fallback(wafer, steps, calls, [first], "max_steps")
            try:
                reply = self.backend.chat(messages, TOOL_SPECS)
            except Exception as e:  # timeouts, HTTP errors: hand the alarm to a person, keep going
                return self._fallback(wafer, steps, calls + 1, [first], "backend_error", f"{type(e).__name__}: {e}")
            calls += 1
            if reply.tool_calls:
                msg = {"role": "assistant", "content": reply.content, "tool_calls": [
                    {"function": {"name": c.name, "arguments": c.args}} for c in reply.tool_calls]}
                if reply.raw is not None:  # provider-native parts (Gemini thought signatures) go back verbatim
                    msg["raw"] = reply.raw
                messages.append(msg)
                for c in reply.tool_calls:
                    out = call_tool(ctx, wafer, c.name, c.args)
                    steps.append({"tool": c.name, "args": c.args, "output": out})
                    messages.append({"role": "tool", "tool_name": c.name, "content": json.dumps(out)})
                continue
            try:
                v = parse_verdict(reply.content, wafer, self._layer(steps))
            except ValueError:
                if repaired:
                    return self._fallback(wafer, steps, calls, [first], "parse")
                repaired = True
                messages += [{"role": "assistant", "content": reply.content}, {"role": "user", "content": REPAIR}]
                continue
            outputs = [first] + [s["output"] for s in steps]
            return AgentRun(v, steps, calls, ungrounded(v.evidence, outputs), model=self.backend.model)

    def _fallback(self, wafer, steps, calls, _outputs, reason, detail: str = "") -> AgentRun:
        msg = f"agent: no valid verdict ({reason}{': ' + detail[:200] if detail else ''})"
        v = Verdict(wafer, "Uncertain", 0.0, [], [msg], self._layer(steps))
        return AgentRun(v, steps, calls, [], reason)

    def __call__(self, ctx: RunContext, wafer: str) -> Verdict:
        return self.run(ctx, wafer).verdict
