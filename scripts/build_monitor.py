"""Build the read-only replay monitoring screen (single HTML file) from precomputed verdicts.

Usage:
  uv run python scripts/build_monitor.py [--split dev] [--agent-file agent-qwen3-8b-v1-r1.json]
"""

import argparse
import os
import sys

os.environ.setdefault("WEAVE_DISABLED", "true")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--agent-file", default="agent-qwen3-8b-v1-r1.json")
    args = ap.parse_args()

    from fdc_copilot.config import ROOT, load_settings

    base = ROOT / "results" / "verdicts" / args.split
    files = {"rule-v1": base / "rule-v1.json", "agent": base / args.agent_file}
    makers = {"rule-v1": f"scripts/run_verifier.py --split {args.split}",
              "agent": f"scripts/run_agent.py --backend <spec> --split {args.split}"}
    missing = [n for n, p in files.items() if not p.exists()]
    if missing:
        for n in missing:
            print(f"missing {files[n]} - create it with: uv run python {makers[n]}", file=sys.stderr)
        return 2

    from fdc_copilot.data.lam import load_lam
    from fdc_copilot.data.split import dev_folds, test_fold
    from fdc_copilot.report.monitor import export_monitor, render_html
    from fdc_copilot.verify.context import build_context

    ws = load_lam(ROOT / load_settings()["lam_etch"]["machine_file"])
    folds = dev_folds() if args.split == "dev" else [test_fold()]
    data = export_monitor({f.name: build_context(ws, f) for f in folds}, files)
    out = ROOT / "results" / "monitor" / ("index.html" if args.split == "dev" else f"index-{args.split}.html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(data), encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
