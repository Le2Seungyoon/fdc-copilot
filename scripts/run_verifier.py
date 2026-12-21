"""Verify front-end alarm candidates with the rule-based verifier B and report post-verification metrics.

Usage:
  uv run python scripts/run_verifier.py [--split dev|test] [--frozen] [--grid] [--wandb] [--hypothesis H02]
"""

import argparse
from pathlib import Path
import itertools
import sys

from fdc_copilot.config import ROOT, load_env, load_settings
from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import PROTOCOL, dev_folds, fold_data, test_fold
from fdc_copilot.evaluation.verification import (
    VerifyResult,
    report,
    run_verification,
    verify_summary,
    write_results,
)
from fdc_copilot.verify.rules import RuleParams, load_rule_params, rule_verify
from fdc_copilot.verify.verdict import Verdict

RESULTS = ROOT / "results" / "verdicts"
GRID = {"high_score": [3, 6, 10], "drift_rescore": [1.0, 1.5, 2.0], "drift_cosine": [0.0, 0.5],
        "loop_min": [0.5, 1.0]}


def select_best(trials: list[tuple[RuleParams, dict]], max_missed: int = 1) -> tuple[RuleParams, dict]:
    ok = [t for t in trials if t[1]["total/missed"] <= max_missed]
    if not ok:
        raise ValueError(f"no trial keeps missed faults <= {max_missed}")
    return min(ok, key=lambda t: (t[1]["total/post_fa_rate"], t[1]["total/uncertain_rate"]))


def front_only(ctx, wafer: str) -> Verdict:
    return Verdict(wafer, "True", 1.0, [], ["detection_summary: front-end alarm, no verification"], "L1")


def main() -> int:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--hypothesis")
    ap.add_argument("--data", default=ROOT / load_settings()["lam_etch"]["machine_file"])
    ap.add_argument("--results-dir", type=Path, default=RESULTS)
    args = ap.parse_args()

    if args.split == "test" and not args.frozen:
        print("test split is opened only after the configuration is frozen (pass --frozen)", file=sys.stderr)
        return 2
    if args.split == "test" and args.grid:
        print("--grid tunes on dev folds only", file=sys.stderr)
        return 2

    ws = load_lam(args.data)
    folds = dev_folds() if args.split == "dev" else [test_fold()]
    log = None
    if args.wandb:
        from fdc_copilot.tracking import build_run_card, data_version, log_run

        group = f"verify|{PROTOCOL[args.split]}|{data_version(args.data)}"
        card_folds = [fold_data(ws, f) for f in folds]

        def log(name: str, config: dict, results: list[VerifyResult]) -> None:
            config = {**config, "split": args.split, "protocol": PROTOCOL[args.split], "front_end": "pca-recenter"}
            log_run(name, group, config, verify_summary(results), build_run_card(config, card_folds, args.data),
                    hypothesis=args.hypothesis)

    base = run_verification(front_only, ws, folds)
    print(report("front-only", base))
    if log:
        log("front-only", {"verifier": "front-only"}, base)

    if args.grid:
        trials = []
        keys = list(GRID)
        for i, values in enumerate(itertools.product(*GRID.values()), start=1):
            p = RuleParams(**dict(zip(keys, values)))
            res = run_verification(lambda c, w, p=p: rule_verify(c, w, p), ws, folds)
            trials.append((p, verify_summary(res)))
            if log:
                log(f"trial-{i:03d}", {"verifier": "rule", **p.to_dict()}, res)
        trials.sort(key=lambda t: (t[1]["total/missed"] > 1, t[1]["total/post_fa_rate"],
                                   t[1]["total/uncertain_rate"]))
        for p, m in trials:
            print(f"{p.to_dict()} post_fa {m['total/post_fa_rate']:.3f} missed {int(m['total/missed'])}"
                  f" uncertain {m['total/uncertain_rate']:.3f}")
        best, m = select_best(trials)
        print(f"chosen: {best.to_dict()}")
        return 0

    p = load_rule_params()
    res = run_verification(lambda c, w: rule_verify(c, w, p), ws, folds)
    print(report("rule-v1", res))
    print(f"wrote {write_results(args.results_dir / args.split / 'rule-v1.json', p.to_dict(), res)}")
    if log:
        log("rule-v1", {"verifier": "rule", **p.to_dict()}, res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
