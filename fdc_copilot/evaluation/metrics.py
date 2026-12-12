"""Fold-level detection metrics."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score

from fdc_copilot.data.lam import Wafer
from fdc_copilot.data.split import Fold, FoldData, fold_data
from fdc_copilot.detect.base import Detector


@dataclass
class FoldResult:
    fold: str
    fa_alarms: int
    n_normal: int
    fault_hits: int
    n_fault: int
    pr_auc: float
    recall_at_fa5_oracle: float
    missed: list[str]


def evaluate_fold(detector: Detector, fd: FoldData) -> FoldResult:
    score = detector.fit(fd.reference, fd.calib).score(fd.X_eval)
    alarm = score > 1
    fault = fd.is_fault
    # Ranking metric: threshold at the 95th percentile of this fold's normal scores (uses eval normals).
    thr = np.quantile(score[~fault], 0.95, method="higher")
    return FoldResult(
        fold=fd.fold.name,
        fa_alarms=int(alarm[~fault].sum()),
        n_normal=int((~fault).sum()),
        fault_hits=int(alarm[fault].sum()),
        n_fault=int(fault.sum()),
        pr_auc=float(average_precision_score(fault, score)),
        recall_at_fa5_oracle=float((score[fault] > thr).mean()),
        missed=[w.fault for w, a, f in zip(fd.eval_wafers, alarm, fault) if f and not a],
    )


def evaluate(make: Callable[[], Detector], ws: list[Wafer], folds: list[Fold]) -> list[FoldResult]:
    return [evaluate_fold(make(), fold_data(ws, f)) for f in folds]


def summary_metrics(results: list[FoldResult]) -> dict[str, float]:
    m: dict[str, float] = {}
    for r in results:
        m[f"{r.fold}/fa_rate"] = r.fa_alarms / r.n_normal
        m[f"{r.fold}/recall"] = r.fault_hits / r.n_fault
        m[f"{r.fold}/pr_auc"] = r.pr_auc
        m[f"{r.fold}/recall_at_fa5_oracle"] = r.recall_at_fa5_oracle
    m["total/fa_rate"] = sum(r.fa_alarms for r in results) / sum(r.n_normal for r in results)
    m["total/recall"] = sum(r.fault_hits for r in results) / sum(r.n_fault for r in results)
    return m
