"""Fold-level detection metrics.

Beyond alarm counts at the label-free control limit (score > 1), a fold result carries what the
detector benchmark compares (see docs/experiment/H04-detector-benchmark.md):

- ranking quality that does not depend on the limit (PR-AUC, ROC-AUC, false alarms needed to
  catch every fault, the weakest fault's score as a margin over the limit);
- routing load for the verification agent under three zones: score <= 1 passes, score >=
  `route_high` alarms directly, anything between is escalated to the agent;
- optional timing: fit time, and per-wafer scoring latency at batch size 1.
"""

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from fdc_copilot.data.features import DEFAULT_BLOCKS
from fdc_copilot.data.lam import Wafer
from fdc_copilot.data.split import Fold, FoldData, fold_data
from fdc_copilot.detect.base import Detector

ROUTE_HIGH = 6.0  # direct-alarm score; the same cut as rule-v1's L1 (configs/rule_b.yaml high_score)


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
    roc_auc: float = float("nan")
    fa_at_full_recall: int = -1        # normals scoring at or above the weakest fault
    weakest_fault: float = float("nan")  # lowest fault score (ratio to limit); < 1 means a miss
    n_escalated: int = 0               # 1 < score < route_high: sent to the agent
    n_direct: int = 0                  # score >= route_high: alarmed without the agent
    direct_normal: int = 0             # normals in the direct zone: false alarms the agent never sees
    fit_s: float = float("nan")
    latency_ms: dict[str, float] = field(default_factory=dict)  # p50 / p95 / max per wafer, batch 1


def score_latency_ms(detector: Detector, X: np.ndarray, repeats: int = 5) -> dict[str, float]:
    """Per-wafer scoring time at batch size 1: median of `repeats` calls per wafer, then p50/p95/max.

    Runs on a copy so the fitted detector is untouched. A sequential detector (pca-adaptive) restarts
    from its initial window on every call, so its figure is one refit plus one score: an upper
    bound on its streaming cost.
    """
    det = copy.deepcopy(detector)
    det.score(X[:1])  # warm-up
    per = []
    for x in X:
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            det.score(x[None, :])
            ts.append(time.perf_counter() - t0)
        per.append(np.median(ts) * 1e3)
    per = np.array(per)
    return {"p50": float(np.median(per)), "p95": float(np.quantile(per, 0.95)), "max": float(per.max())}


def evaluate_fold(detector: Detector, fd: FoldData, route_high: float = ROUTE_HIGH,
                  timing: bool = False) -> FoldResult:
    t0 = time.perf_counter()
    detector.fit(fd.reference, fd.calib)
    fit_s = time.perf_counter() - t0
    score = detector.score(fd.X_eval)
    alarm = score > 1
    fault = fd.is_fault
    both = 0 < fault.sum() < len(fault)
    # Ranking metric: threshold at the 95th percentile of this fold's normal scores (uses eval normals).
    thr = np.quantile(score[~fault], 0.95, method="higher")
    weakest = float(score[fault].min()) if fault.any() else float("nan")
    direct = score >= route_high
    return FoldResult(
        fold=fd.fold.name,
        fa_alarms=int(alarm[~fault].sum()),
        n_normal=int((~fault).sum()),
        fault_hits=int(alarm[fault].sum()),
        n_fault=int(fault.sum()),
        pr_auc=float(average_precision_score(fault, score)),
        recall_at_fa5_oracle=float((score[fault] > thr).mean()),
        missed=[w.fault for w, a, f in zip(fd.eval_wafers, alarm, fault) if f and not a],
        roc_auc=float(roc_auc_score(fault, score)) if both else float("nan"),
        fa_at_full_recall=int((score[~fault] >= weakest).sum()) if fault.any() else -1,
        weakest_fault=weakest,
        n_escalated=int((alarm & ~direct).sum()),
        n_direct=int(direct.sum()),
        direct_normal=int((direct & ~fault).sum()),
        fit_s=fit_s,
        latency_ms=score_latency_ms(detector, fd.X_eval) if timing else {},
    )


def evaluate(make: Callable[[], Detector], ws: list[Wafer], folds: list[Fold],
             route_high: float = ROUTE_HIGH, timing: bool = False,
             preprocess: str = "pooled", blocks: tuple[str, ...] = DEFAULT_BLOCKS) -> list[FoldResult]:
    return [evaluate_fold(make(), fold_data(ws, f, preprocess=preprocess, blocks=blocks), route_high, timing)
            for f in folds]


def summary_metrics(results: list[FoldResult]) -> dict[str, float]:
    m: dict[str, float] = {}
    for r in results:
        m[f"{r.fold}/fa_rate"] = r.fa_alarms / r.n_normal
        m[f"{r.fold}/recall"] = r.fault_hits / r.n_fault
        m[f"{r.fold}/pr_auc"] = r.pr_auc
        m[f"{r.fold}/recall_at_fa5_oracle"] = r.recall_at_fa5_oracle
        m[f"{r.fold}/roc_auc"] = r.roc_auc
        m[f"{r.fold}/fa_at_full_recall"] = r.fa_at_full_recall
        m[f"{r.fold}/escalation_rate"] = r.n_escalated / (r.n_normal + r.n_fault)
    n_eval = sum(r.n_normal + r.n_fault for r in results)
    m["total/fa_rate"] = sum(r.fa_alarms for r in results) / sum(r.n_normal for r in results)
    m["total/recall"] = sum(r.fault_hits for r in results) / sum(r.n_fault for r in results)
    m["total/missed"] = sum(len(r.missed) for r in results)
    m["total/escalation_rate"] = sum(r.n_escalated for r in results) / n_eval
    m["total/direct_normal"] = sum(r.direct_normal for r in results)
    m["total/weakest_fault"] = min(r.weakest_fault for r in results)
    m["total/worst_fold_fa_rate"] = max(r.fa_alarms / r.n_normal for r in results)
    if all(r.latency_ms for r in results):
        m["total/latency_p95_ms"] = max(r.latency_ms["p95"] for r in results)
    return m
