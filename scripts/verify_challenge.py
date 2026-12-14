"""Print the challenge scenarios and the top-1 cause baseline on the LAM data.

Usage: uv run python scripts/verify_challenge.py [--data PATH]
"""

import argparse

from fdc_copilot.analysis.challenge import EXPERIMENTS, run_scenarios, top1_cause_hits, variable_ranks
from fdc_copilot.config import ROOT, load_settings
from fdc_copilot.data.features import summary_matrix
from fdc_copilot.data.lam import load_lam
from fdc_copilot.detect.pca import PCAMonitor

LABELS = {
    "static": "static: other runs",
    "same_run": "same run (LOO, uses later wafers)",
    "recenter": "other runs + mean of first 5 wafers",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / load_settings()["lam_etch"]["machine_file"])
    ws = load_lam(ap.parse_args().data)

    print("== Problem 1: run condition change -> false alarms (PCA T2/SPE, 99% LOO limits) ==")
    print(f"{'scenario':38} {'false alarms (normal)':>24} {'recall (faults)':>16}")
    for key, r in run_scenarios(ws).items():
        fa = f"{r.fa_alarms}/{r.fa_total} = {r.fa_rate:.0%}"
        print(f"{LABELS[key]:38} {fa:>24} {f'{r.fault_hits}/{r.fault_total}':>16}")

    print("\n== Problem 2: is the faulted variable the top contributor? (same-run baseline) ==")
    hits = top1_cause_hits(ws, runs=EXPERIMENTS)
    n = sum(w.fault is not None for w in ws)
    print("top-1 hits: " + ", ".join(f"{k} {v}/{n}" for k, v in hits.items()))
    for e in EXPERIMENTS:
        m = PCAMonitor().fit(summary_matrix([w for w in ws if w.experiment == e and w.fault is None]))
        for w in (w for w in ws if w.experiment == e and w.fault):
            top = variable_ranks(m, summary_matrix([w])[0])["spe"][:3]
            print(f"  {w.name} {w.fault:9} top-3 SPE: {', '.join(top)}")


if __name__ == "__main__":
    main()
