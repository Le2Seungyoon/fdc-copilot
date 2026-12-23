"""Run a verifier (rule B or agent C) as a Weave Evaluation and turn its predictions into fold metrics.

The predictions are stored on the model while Weave calls predict, so the LLM runs once per candidate.
"""

import asyncio
from collections.abc import Callable

import weave
from pydantic import PrivateAttr

from fdc_copilot.agent.agent import AgentRun, AgentVerifier
from fdc_copilot.agent.backend import ChatBackend, make_backend
from fdc_copilot.evaluation.verification import VerifyResult, evaluate_verification
from fdc_copilot.verify.context import RunContext
from fdc_copilot.verify.rules import load_rule_params, rule_verify
from fdc_copilot.verify.verdict import Verdict


def candidate_rows(contexts: dict[str, RunContext], limit: int | None = None) -> list[dict]:
    rows = []
    for fold, ctx in contexts.items():
        for w in ctx.candidates()[:limit]:
            rows.append({"fold": fold, "wafer": w})  # labels stay out of the traced dataset
    return rows


class VerifierModel(weave.Model):
    kind: str = "agent"            # "rule" or "agent"
    backend: str = ""              # e.g. "ollama:qwen3:8b"; empty for the rule verifier
    prompt_version: str = "v1"
    max_steps: int = 10

    _contexts: dict = PrivateAttr(default_factory=dict)
    _store: dict = PrivateAttr(default_factory=dict)
    _factory: Callable[[], ChatBackend] | None = PrivateAttr(default=None)
    _agent: AgentVerifier | None = PrivateAttr(default=None)

    def set_backend_factory(self, factory: Callable[[], ChatBackend]) -> None:
        self._factory = factory

    def _verifier(self) -> AgentVerifier:
        if self._agent is None:
            backend = self._factory() if self._factory else make_backend(self.backend)
            self._agent = AgentVerifier(backend, self.prompt_version, self.max_steps)
        return self._agent

    @weave.op
    def predict(self, fold: str, wafer: str) -> dict:
        ctx = self._contexts[fold]
        if self.kind == "rule":
            v = rule_verify(ctx, wafer, load_rule_params())
            self._store[(fold, wafer)] = v
            return {**v.to_dict(), "llm_calls": 0, "ungrounded": 0}
        try:
            run = self._verifier().run(ctx, wafer)
        except Exception as e:  # never lose a whole repeat to one wafer: hand it to a person, count it
            run = AgentRun(Verdict(wafer, "Uncertain", 0.0, [], [f"agent: error ({type(e).__name__}: {e})"[:240]],
                                   "L1"), fallback="error")
        self._store[(fold, wafer)] = run
        return {**run.verdict.to_dict(), "llm_calls": run.llm_calls, "ungrounded": len(run.ungrounded),
                "fallback": run.fallback}


class AlarmScorer(weave.Scorer):
    """Looks the label up itself, so the Weave dataset (and its traces) never carries it."""

    _truth: dict = PrivateAttr(default_factory=dict)

    @weave.op
    def score(self, output: dict, fold: str, wafer: str) -> dict:
        is_fault = self._truth[(fold, wafer)]
        kept = output.get("label") != "False"
        return {"alarm_kept": kept, "false_alarm_kept": (not is_fault) and kept,
                "fault_missed": is_fault and not kept}


def alarm_scorer(contexts: dict[str, RunContext]) -> AlarmScorer:
    s = AlarmScorer()
    s._truth = {(f, w): c.run[c.index(w)].fault is not None for f, c in contexts.items() for w in c.candidates()}
    return s


def _verdict(x: AgentRun | Verdict) -> Verdict:
    return x.verdict if isinstance(x, AgentRun) else x


def evaluate_model(model: VerifierModel, contexts: dict[str, RunContext], name: str,
                   limit: int | None = None) -> list[VerifyResult]:
    model._contexts = contexts
    model._store = {}
    rows = candidate_rows(contexts, limit)
    asyncio.run(weave.Evaluation(name=name, dataset=rows, scorers=[alarm_scorer(contexts)]).evaluate(model))
    out = []
    for fold, ctx in contexts.items():
        names = [r["wafer"] for r in rows if r["fold"] == fold]
        verdicts = {w: _verdict(model._store[(fold, w)]) for w in names if (fold, w) in model._store}
        out.append(evaluate_verification(ctx, verdicts, only=None if limit is None else names))
    return out


def agent_runs(model: VerifierModel) -> dict[tuple[str, str], AgentRun]:
    return {k: v for k, v in model._store.items() if isinstance(v, AgentRun)}


def agent_extra_metrics(model: VerifierModel) -> dict[str, float]:
    runs = list(agent_runs(model).values())
    n = max(len(runs), 1)
    return {
        "total/llm_calls_per_wafer": sum(r.llm_calls for r in runs) / n,
        "total/ungrounded_rate": sum(bool(r.ungrounded) for r in runs) / n,
        "total/fallback_rate": sum(r.fallback is not None for r in runs) / n,
        "total/backend_error_count": sum(r.fallback == "backend_error" for r in runs),
        "total/error_count": sum(r.fallback == "error" for r in runs),
    }


def run_failures(extra: dict) -> int:
    """Wafers whose verdict came from an outage or a crash, not from the agent's judgement."""
    return int(extra["total/backend_error_count"] + extra["total/error_count"])
