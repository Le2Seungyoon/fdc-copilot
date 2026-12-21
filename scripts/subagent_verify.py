"""Agent C driven by an outside LLM session (e.g. Claude subagents) instead of an HTTP backend.

The outside agent sees only what this CLI prints: the prompt, tool outputs, no labels.
  list    --split test                                  candidate wafers per fold
  prompt  --split test --fold F --wafer W               system prompt + first message
  tool    --split test --fold F --wafer W --name N [--args JSON]
  verdict --split test --fold F --wafer W --json JSON   store the final answer
  ingest  --split test --name agent-haiku-subagent-v1   score all stored answers (needs labels; run by the operator)
Steps and verdicts are kept under results/subagent/<split>/.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from fdc_copilot.config import ROOT, load_settings


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)


def _contexts(split: str):
    from fdc_copilot.data.lam import load_lam
    from fdc_copilot.data.split import dev_folds, test_fold
    from fdc_copilot.verify.context import build_context

    ws = load_lam(ROOT / load_settings()["lam_etch"]["machine_file"])
    folds = dev_folds() if split == "dev" else [test_fold()]
    return {f.name: build_context(ws, f) for f in folds}


def _dir(split: str) -> Path:
    d = ROOT / "results" / "subagent" / split
    d.mkdir(parents=True, exist_ok=True)
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "prompt", "tool", "verdict", "ingest"])
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--fold")
    ap.add_argument("--wafer")
    ap.add_argument("--name")
    ap.add_argument("--args", default="{}")
    ap.add_argument("--json")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ctxs = _contexts(a.split)
    d = _dir(a.split)

    if a.cmd == "list":
        for f, c in ctxs.items():
            for w in c.candidates():
                print(f"{f}\t{w}")
        return 0

    if a.cmd == "ingest":
        from fdc_copilot.agent.agent import AgentVerifier, parse_verdict
        from fdc_copilot.agent.grounding import ungrounded
        from fdc_copilot.evaluation.verification import evaluate_verification, report, write_results
        from fdc_copilot.verify.tools import detection_summary
        from fdc_copilot.verify.verdict import Verdict

        results, runs = [], {}
        for f, c in ctxs.items():
            verdicts = {}
            for w in c.candidates():
                key = f"{_safe(f)}__{_safe(w)}"
                sp = d / f"{key}.steps.jsonl"
                steps = [json.loads(x) for x in sp.read_text(encoding="utf-8").splitlines()] if sp.exists() else []
                layer = AgentVerifier._layer(steps)
                vp = d / f"{key}.verdict.json"
                if vp.exists():
                    v = parse_verdict(vp.read_text(encoding="utf-8"), w, layer)
                    ug = ungrounded(v.evidence, [detection_summary(c, w)] + [s["output"] for s in steps])
                    fb = None
                else:
                    v, ug, fb = Verdict(w, "Uncertain", 0.0, [], ["agent: no verdict stored"], layer), [], "missing"
                verdicts[w] = v
                runs[f"{f}|{w}"] = {"verdict": v.to_dict(), "steps": steps, "ungrounded": ug, "fallback": fb}
            results.append(evaluate_verification(c, verdicts))
        missing = sum(r["fallback"] == "missing" for r in runs.values())
        suffix = "-incomplete" if missing else ""
        out = write_results(ROOT / "results" / "verdicts" / a.split / f"{a.name}-r1{suffix}.json",
                            {"verifier": "agent", "backend": "claude-subagent", "model": "claude-haiku-5-5",
                             "prompt_version": "v1", "repeat": 1}, results, {"agent_runs": runs})
        print(report(a.name, results), f"| missing {missing} ->", out)
        return 0

    c = ctxs[a.fold]
    if a.wafer not in c.candidates():
        print(f"{a.wafer} is not a candidate of {a.fold}", file=sys.stderr)
        return 2
    key = f"{_safe(a.fold)}__{_safe(a.wafer)}"

    if a.cmd == "prompt":
        from fdc_copilot.agent.prompts import PROMPTS
        from fdc_copilot.agent.toolspec import TOOL_SPECS
        from fdc_copilot.verify.tools import detection_summary

        print(PROMPTS["v1"])
        print("Tools (call them with the `tool` command):")
        for t in TOOL_SPECS:
            fn = t["function"]
            print(f"- {fn['name']}{list(fn['parameters']['properties'])}: {fn['description']}")
        print(f"\nAlarm candidate {a.wafer}. detection_summary: {json.dumps(detection_summary(c, a.wafer))}")
        return 0

    if a.cmd == "tool":
        from fdc_copilot.agent.toolspec import call_tool

        args = json.loads(a.args)
        out = call_tool(c, a.wafer, a.name, args)
        with (d / f"{key}.steps.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"tool": a.name, "args": args, "output": out}, ensure_ascii=False) + "\n")
        print(json.dumps(out, ensure_ascii=False))
        return 0

    if a.cmd == "verdict":
        from fdc_copilot.agent.agent import parse_verdict

        parse_verdict(a.json, a.wafer, "L1")  # reject malformed answers now
        (d / f"{key}.verdict.json").write_text(a.json, encoding="utf-8")
        print("stored")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
