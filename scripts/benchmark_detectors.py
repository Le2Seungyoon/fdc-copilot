"""Detector benchmark on the three leave-one-run-out folds (H04): accuracy, agent routing load and latency in one table.

Usage:
  python scripts/benchmark_detectors.py [--detectors all|a,b] [--preprocess pooled,run-centered]
                                        [--features ev,ev+oes,ev+rfm,ev+oes+rfm] [--wafers all|common]
                                        [--route-high 6] [--wandb] [--hypothesis H04] [--merge] [--out benchmark.json]

Writes results/detect/loro3-v1/<out> (default benchmark.json) and prints a markdown table. Selection rule (H04):
missed faults <= 1 and no single-value fold (every wafer passed or every wafer alarmed), then lowest
agent escalation rate, then lowest p95 scoring latency.

H15: --features adds OES / RFM summary blocks after the EV block; --wafers common keeps only the
123 wafers present in all three files, so every feature set is compared on the same wafers. Runs
scored that way are named `<detector>[+<preprocess>]@<features>`.
"""

import argparse
import json
import platform
import sys
import time
from collections import Counter
from statistics import mean

import numpy as np

from fdc_copilot.config import ROOT, load_env, load_settings
from fdc_copilot.data.features import parse_blocks, wafer_summary
from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.spectra import attach, load_oes, load_rfm
from fdc_copilot.data.split import PREPROCESS, PROTOCOL, fold_data, folds as all_folds
from fdc_copilot.detect.registry import DETECTORS, family
from fdc_copilot.evaluation.metrics import ROUTE_HIGH, evaluate


def feature_latency_ms(ws, repeats: int = 5) -> dict[str, float]:
    per = []
    for w in ws:
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            wafer_summary(w)
            ts.append(time.perf_counter() - t0)
        per.append(np.median(ts) * 1e3)
    return {"p50": float(np.median(per)), "p95": float(np.quantile(per, 0.95)), "max": float(np.max(per))}


def machine() -> str:
    return f"{platform.processor() or platform.machine()}, {platform.system()} {platform.release()}, Python {platform.python_version()}"


def main() -> int:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--detectors", default="all")
    ap.add_argument("--preprocess", default=",".join(PREPROCESS),
                    help="reference preprocessing: pooled (runs stacked as is), run-centered (each run's mean removed)")
    ap.add_argument("--route-high", type=float, default=ROUTE_HIGH)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--hypothesis")
    ap.add_argument("--merge", action="store_true",
                    help="keep the other runs already in benchmark.json and replace only the runs scored now")
    ap.add_argument("--features", default="ev",
                    help="comma-separated feature sets, each a '+'-joined list of blocks starting with ev")
    ap.add_argument("--wafers", default="all", choices=("all", "common"),
                    help="common: only wafers present in the EV, OES and RFM files")
    ap.add_argument("--out", default="benchmark.json")
    settings = load_settings()["lam_etch"]
    ap.add_argument("--data", default=ROOT / settings["machine_file"])
    args = ap.parse_args()

    names = list(DETECTORS) if args.detectors == "all" else args.detectors.split(",")
    unknown = [n for n in names if n not in DETECTORS]
    if unknown:
        print(f"unknown detectors: {', '.join(unknown)}", file=sys.stderr)
        return 2
    preprocess = args.preprocess.split(",")
    if bad := [p for p in preprocess if p not in PREPROCESS]:
        print(f"unknown preprocess: {', '.join(bad)} (choose from {', '.join(PREPROCESS)})", file=sys.stderr)
        return 2

    feature_sets = [parse_blocks(f) for f in args.features.split(",")]
    ws = load_lam(args.data)
    if args.wafers == "common" or any(len(b) > 1 for b in feature_sets):
        if args.wafers != "common":
            print("OES / RFM blocks need --wafers common", file=sys.stderr)
            return 2
        ws = attach(ws, load_oes(ROOT / settings["oes_file"]), load_rfm(ROOT / settings["rfm_file"]))
    folds = all_folds()
    feat = feature_latency_ms(ws)
    if args.wandb:
        from fdc_copilot.tracking import build_run_card, data_version, log_run

        group = f"detect-bench|{PROTOCOL}|{data_version(args.data)}"
        card_folds = {(pp, b): [fold_data(ws, f, preprocess=pp, blocks=b) for f in folds]
                      for pp in preprocess for b in feature_sets}

    rows = []
    for pp, blocks, name in [(pp, b, name) for pp in preprocess for b in feature_sets for name in names]:
        run_name = name if pp == "pooled" else f"{name}+{pp}"
        if args.wafers == "common":
            run_name += "@" + "+".join(blocks)
        results = evaluate(DETECTORS[name], ws, folds, route_high=args.route_high, timing=True, preprocess=pp,
                           blocks=blocks)
        missed = [f for r in results for f in r.missed]
        # a fold where every wafer gets the same call (all pass or all alarm) is a guess, not a detector
        single = any(r.fa_alarms + r.fault_hits in (0, r.n_normal + r.n_fault) for r in results)
        # every leaderboard value is the mean of the three folds
        lb = {
            "leaderboard/eligible": int(len(missed) <= 1 and not single),
            "leaderboard/single_value": int(single),
            "leaderboard/passes_recall": int(len(missed) <= 1),  # at most 1 missed fault over the 3 folds
            "leaderboard/missed": mean([len(r.missed) for r in results]),
            "leaderboard/recall": mean([r.fault_hits / r.n_fault for r in results]),
            "leaderboard/fa_rate": mean([r.fa_alarms / r.n_normal for r in results]),
            "leaderboard/escalation_rate": mean([r.n_escalated / (r.n_normal + r.n_fault) for r in results]),
            "leaderboard/direct_fa_rate": mean([r.direct_normal / r.n_normal for r in results]),
            "leaderboard/pr_auc": mean([r.pr_auc for r in results]),
            "leaderboard/roc_auc": mean([r.roc_auc for r in results]),
            "leaderboard/latency_p95_ms": mean([r.latency_ms["p95"] for r in results]),
            "leaderboard/fit_s": mean([r.fit_s for r in results]),
        }
        rows.append({
            "run": run_name,
            "detector": name,
            "preprocess": pp,
            "features": "+".join(blocks),
            "wafers": args.wafers,
            **{k.removeprefix("leaderboard/"): v for k, v in lb.items()},
            "missed_faults": missed,
            "missed_families": dict(Counter(f.split()[0] for f in missed)),
            "folds": {r.fold: {"fa": r.fa_alarms, "n_normal": r.n_normal, "hits": r.fault_hits, "n_fault": r.n_fault,
                               "escalated": r.n_escalated, "direct_normal": r.direct_normal,
                               "fa_at_full_recall": r.fa_at_full_recall, "weakest_fault": r.weakest_fault,
                               "pr_auc": r.pr_auc, "roc_auc": r.roc_auc, "latency_ms": r.latency_ms}
                      for r in results},
        })
        if args.wandb:
            config = {"detector": name, "family": family(name),
                      "preprocess": pp, "features": "+".join(blocks), "wafers": args.wafers, "protocol": PROTOCOL, "route_high": args.route_high, "machine": machine(),
                      "feature_latency_p50_ms": feat["p50"]}
            log_run(run_name, group, config, lb, build_run_card(config, card_folds[(pp, blocks)], args.data),
                    hypothesis=args.hypothesis)

    out = ROOT / "results" / "detect" / PROTOCOL / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = rows
    if args.merge and out.exists():
        new = {r["run"] for r in rows}
        saved = [r for r in json.loads(out.read_text(encoding="utf-8"))["rows"] if r["run"] not in new] + rows
    out.write_text(json.dumps({"route_high": args.route_high, "machine": machine(), "feature_latency_ms": feat,
                               "rows": saved}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"machine: {machine()}")
    print(f"feature extraction per wafer: p50 {feat['p50']:.2f} ms (common to all detectors)")
    print(f"routing: score <= 1 pass | 1 < score < {args.route_high:g} agent | score >= {args.route_high:g} direct alarm")
    print(f"all values are means over {len(folds)} folds ({', '.join(f.name for f in folds)})\n")
    print("| detector | eligible | missed | recall | FA rate | agent calls | direct FA | PR-AUC | ROC-AUC | p95 ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        fam = ", ".join(f"{k} {v}" for k, v in r["missed_families"].items())
        ok = "yes" if r["eligible"] else ("no (single value)" if r["single_value"] else "no")
        print(f"| {r['run']} | {ok} | {r['missed']:.2f}{f' ({fam})' if fam else ''} | {r['recall']:.0%} "
              f"| {r['fa_rate']:.0%} | {r['escalation_rate']:.0%} | {r['direct_fa_rate']:.0%} "
              f"| {r['pr_auc']:.2f} | {r['roc_auc']:.2f} | {r['latency_p95_ms']:.2f} |")
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
