"""Verify front-end alarm candidates with the LLM agent C (optionally next to rule-v1) as Weave Evaluations.

Usage:
  uv run python scripts/run_agent.py --backend ollama:qwen3:8b [--prompt v1] [--split dev] ...
  uv run python scripts/run_agent.py --split test --frozen      # runs configs/agent_c.yaml only

Options:
  [--prompt v1] [--max-steps 10]
                                     [--repeats 3] [--fold 31->29] [--limit N] [--weave] [--wandb]
                                     [--hypothesis H03] [--with-rule]
"""

import argparse
import os
import re
import sys
from pathlib import Path

import yaml

from fdc_copilot.config import load_env  # noqa: E402

load_env()  # GEMINI_API_KEY, WANDB_* from .env (shell values win)
os.environ.setdefault("WEAVE_PARALLELISM", "1")  # one local GPU: candidates run one at a time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend")
    ap.add_argument("--prompt")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--agent-config", default=Path(__file__).resolve().parents[1] / "configs" / "agent_c.yaml")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--start-repeat", type=int, default=1, help="number of the first repeat (to add repeats)")
    ap.add_argument("--fold")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--weave", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--hypothesis")
    ap.add_argument("--with-rule", action="store_true")
    ap.add_argument("--data")
    args = ap.parse_args()

    if args.split == "test" and not args.frozen:
        print("test split is opened only after the configuration is frozen (pass --frozen)", file=sys.stderr)
        return 2
    if args.limit and args.wandb:
        print("--limit runs are smoke runs and are not logged to wandb", file=sys.stderr)
        return 2
    if args.fold and args.wandb:
        print("--fold runs cover one fold and are not logged to wandb as leaderboard candidates", file=sys.stderr)
        return 2
    if args.frozen:
        cfg_path = Path(args.agent_config)
        if not cfg_path.exists():
            print(f"--frozen needs the frozen agent config {cfg_path}", file=sys.stderr)
            return 2
        if args.backend or args.prompt or args.max_steps:
            print("--frozen runs the frozen config only; drop --backend/--prompt/--max-steps", file=sys.stderr)
            return 2
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        args.backend, args.prompt, args.max_steps = cfg["backend"], cfg["prompt_version"], cfg["max_steps"]
    if not args.backend:
        print("--backend is required (e.g. ollama:qwen3:8b)", file=sys.stderr)
        return 2
    args.prompt = args.prompt or "v1"
    args.max_steps = args.max_steps or 10

    root = Path(__file__).resolve().parents[1]
    tag = re.sub(r"[^A-Za-z0-9-]+", "-", args.backend.partition(":")[2]).strip("-")
    name = f"agent-{tag}-{args.prompt}"
    repeats = range(args.start_repeat, args.start_repeat + args.repeats)
    out_dir = root / "results" / "verdicts" / args.split
    taken = [p.name for i in repeats for p in out_dir.glob(f"{name}-r{i}.json")]
    if taken and not args.limit:
        print(f"already recorded: {', '.join(taken)}; use --start-repeat to add repeats", file=sys.stderr)
        return 2
    if not args.weave:
        os.environ["WEAVE_DISABLED"] = "true"

    import weave

    from fdc_copilot.agent.backend import make_backend
    from fdc_copilot.agent.weave_eval import (
        VerifierModel,
        agent_extra_metrics,
        agent_runs,
        evaluate_model,
        run_failures,
    )
    from fdc_copilot.config import ROOT, load_settings
    from fdc_copilot.data.lam import load_lam
    from fdc_copilot.data.split import PROTOCOL, dev_folds, fold_data, test_fold
    from fdc_copilot.evaluation.verification import report, verify_summary, write_results
    from fdc_copilot.verify.context import build_context

    data = args.data or ROOT / load_settings()["lam_etch"]["machine_file"]
    project = os.getenv("WANDB_PROJECT", "fdc-copilot")
    if args.weave:
        weave.init(project)
    ws = load_lam(data)
    folds = dev_folds() if args.split == "dev" else [test_fold()]
    if args.fold:
        folds = [f for f in folds if f.name == args.fold]
        if not folds:
            print(f"unknown fold {args.fold}", file=sys.stderr)
            return 2
    contexts = {f.name: build_context(ws, f) for f in folds}
    eval_name = f"verify-{args.split}" + (f"-limit{args.limit}" if args.limit else "")
    log = None
    if args.wandb:
        from fdc_copilot.tracking import build_run_card, data_version, log_run

        group = f"verify|{PROTOCOL[args.split]}|{data_version(data)}"
        card_folds = [fold_data(ws, f) for f in folds]

        def log(name, config, metrics):
            config = {**config, "split": args.split, "protocol": PROTOCOL[args.split], "front_end": "pca-recenter"}
            log_run(name, group, config, metrics, build_run_card(config, card_folds, data), hypothesis=args.hypothesis)

    if args.with_rule:
        rule = VerifierModel(name="rule-v1", kind="rule")
        print(report("rule-v1", evaluate_model(rule, contexts, eval_name, args.limit)))

    backend_info = {**make_backend(args.backend).describe(), "weave_version": weave.__version__}
    band = []
    failed = 0
    for i in repeats:
        model = VerifierModel(name=name, kind="agent", backend=args.backend, prompt_version=args.prompt,
                              max_steps=args.max_steps)
        results = evaluate_model(model, contexts, eval_name, args.limit)
        extra = agent_extra_metrics(model)
        metrics = {**verify_summary(results), **extra}
        band.append(metrics)
        print(report(f"{name} r{i}", results)
              + f" | calls/wafer {extra['total/llm_calls_per_wafer']:.1f}"
                f" ungrounded {extra['total/ungrounded_rate']:.2f} fallback {extra['total/fallback_rate']:.2f}")
        steps = {f"{f}|{w}": r.to_dict() for (f, w), r in agent_runs(model).items()}
        suffix = f"-limit{args.limit}" if args.limit else ""
        config = {"verifier": "agent", **backend_info, "prompt_version": args.prompt,
                  "max_steps": args.max_steps, "repeat": i}
        bad = run_failures(extra)
        if bad:  # an outage or crash is not the agent's judgement: keep it off the leaderboard
            suffix += "-incomplete"
            failed += 1
            print(f"  {bad} wafer(s) fell back on backend errors or crashes; not logged to wandb", file=sys.stderr)
        write_results(ROOT / "results" / "verdicts" / args.split / f"{name}-r{i}{suffix}.json", config, results,
                      {"agent_runs": steps, "agent_metrics": extra})
        if log and not bad:
            log(name, config, metrics)
    if len(band) > 1:
        post = [m["total/post_fa_rate"] for m in band]
        missed = [int(m["total/missed"]) for m in band]
        print(f"band {name}: post FA {min(post):.3f}-{max(post):.3f}, missed {min(missed)}-{max(missed)}")
    return 3 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
