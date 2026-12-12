"""Evaluate the detector ladder on dev folds (or, once frozen, on the test run).

Usage:
  uv run python scripts/run_detectors.py [--split dev|test] [--frozen] [--detectors all|a,b]
                                         [--wandb] [--hypothesis H01]
"""

import argparse
import sys

from fdc_copilot.config import ROOT, load_settings
from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import dev_folds, fold_data, test_fold
from fdc_copilot.detect.pyod_scan import PYOD_CANDIDATES
from fdc_copilot.detect.statistical import PCAAdaptive, PCARecenter, PCAStatic, UnivariateZ
from fdc_copilot.evaluation.metrics import evaluate, summary_metrics

DETECTORS = {
    "univariate-zscore": UnivariateZ,
    "pca-static": PCAStatic,
    "pca-recenter": PCARecenter,
    "pca-adaptive": PCAAdaptive,
    **PYOD_CANDIDATES,
}
PROTOCOL = {"dev": "dev-loro-v1", "test": "test-v1"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--frozen", action="store_true")
    ap.add_argument("--detectors", default="all")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--hypothesis")
    ap.add_argument("--data", default=ROOT / load_settings()["lam_etch"]["machine_file"])
    args = ap.parse_args()

    if args.split == "test" and not args.frozen:
        print("test split is opened only after the configuration is frozen (pass --frozen)", file=sys.stderr)
        return 2
    names = list(DETECTORS) if args.detectors == "all" else args.detectors.split(",")
    unknown = [n for n in names if n not in DETECTORS]
    if unknown:
        print(f"unknown detectors: {', '.join(unknown)}", file=sys.stderr)
        return 2

    ws = load_lam(args.data)
    folds = dev_folds() if args.split == "dev" else [test_fold()]
    if args.wandb:
        from fdc_copilot.tracking import build_run_card, data_version, log_run

        group = f"detect|{PROTOCOL[args.split]}|{data_version(args.data)}"
        card_folds = [fold_data(ws, f) for f in folds]

    for name in names:
        results = evaluate(DETECTORS[name], ws, folds)
        parts = [
            f"{r.fold}: FA {r.fa_alarms}/{r.n_normal} recall {r.fault_hits}/{r.n_fault} PR-AUC {r.pr_auc:.2f}"
            for r in results
        ]
        fa = sum(r.fa_alarms for r in results)
        nn = sum(r.n_normal for r in results)
        hits = sum(r.fault_hits for r in results)
        nf = sum(r.n_fault for r in results)
        missed = [m for r in results for m in r.missed]
        print(f"{name:18} | " + " | ".join(parts) + f" | total FA {fa}/{nn} recall {hits}/{nf}"
              + (f" missed: {', '.join(missed)}" if missed else ""))
        if args.wandb:
            config = {"detector": name, "split": args.split, "protocol": PROTOCOL[args.split]}
            log_run(name, group, config, summary_metrics(results),
                    build_run_card(config, card_folds, args.data), hypothesis=args.hypothesis)
    return 0


if __name__ == "__main__":
    sys.exit(main())
