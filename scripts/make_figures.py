"""Draw the optimization figures from recorded results.

Usage:
  uv run python scripts/make_figures.py [--split dev] [--agent-prefix agent-qwen3-8b-v1]
"""

import argparse
import json
import os
import sys

os.environ.setdefault("WEAVE_DISABLED", "true")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--agent-prefix", default="agent-qwen3-8b-v1")
    args = ap.parse_args()

    from fdc_copilot.config import ROOT, load_settings

    base = ROOT / "results" / "verdicts" / args.split
    rule_file = base / "rule-v1.json"
    agent_files = sorted(p for p in base.glob(f"{args.agent_prefix}-r[0-9]*.json") if "incomplete" not in p.stem)
    agent_files = [p for p in agent_files if "limit" not in p.name]
    problems = []
    if not rule_file.exists():
        problems.append(f"missing {rule_file} - create it with: uv run python scripts/run_verifier.py --split {args.split}")
    if not agent_files:
        problems.append(f"no {args.agent_prefix}-r*.json in {base} - create them with: "
                        f"uv run python scripts/run_agent.py --backend <spec> --split {args.split}")
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2

    from fdc_copilot.data.lam import load_lam
    from fdc_copilot.data.split import dev_folds, test_fold
    from fdc_copilot.detect.statistical import PCAAdaptive
    from fdc_copilot.evaluation.metrics import evaluate, summary_metrics
    from fdc_copilot.report.figures import plot_layers, plot_stages, stage_table

    load = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    rule = load(rule_file)
    agents = [load(p) for p in agent_files]
    s = rule["summary"]
    ws = load_lam(ROOT / load_settings()["lam_etch"]["machine_file"])
    folds = dev_folds() if args.split == "dev" else [test_fold()]
    res = evaluate(PCAAdaptive, ws, folds)
    n_fault = sum(r.n_fault for r in res)

    def final(m: dict) -> dict:  # missed = faults left without an alarm at the end (front misses included)
        return {**m, "total/missed": round(n_fault * (1 - m["total/final_recall"]))}

    detected = sum(r["fault"] is not None for r in rule["rows"])
    front = {"total/post_fa_rate": s["total/front_fa_rate"], "total/missed": n_fault - detected}
    adaptive = {"total/post_fa_rate": summary_metrics(res)["total/fa_rate"],
                "total/missed": sum(r.n_fault - r.fault_hits for r in res)}
    rows = stage_table(front, adaptive, final(s), [final(a["summary"]) for a in agents])
    title = "개발 fold 검증 후 오경보율" if args.split == "dev" else "시험 회차(33) 검증 후 오경보율"
    out = ROOT / "results" / "figures"
    for p in (plot_stages(rows, out / f"stages_{args.split}.png", title),
              plot_layers(rule["rows"], agents[0]["rows"], out / f"layers_{args.split}.png")):
        print(f"wrote {p.relative_to(ROOT)}")
    for r in rows:
        print(f"{r['stage']:12} FA {r['fa_rate']:.3f} [{r['fa_lo']:.3f}, {r['fa_hi']:.3f}] missed {r['missed']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
