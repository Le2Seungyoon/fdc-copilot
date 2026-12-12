import numpy as np
import pytest

from fdc_copilot.data.lam import Wafer
from fdc_copilot.data.split import Fold, FoldData
from fdc_copilot.evaluation.metrics import FoldResult, evaluate_fold, summary_metrics


class Const:
    name = "const"

    def __init__(self, s):
        self.s = s

    def fit(self, r, c):
        return self

    def score(self, X):
        return np.asarray(self.s, dtype=float)


def _fd(is_fault):
    ws = [
        Wafer(f"l29{i:02d}", "29", i, "TCP +1" if f else None, np.zeros((2, 21)))
        for i, f in enumerate(is_fault, 1)
    ]
    return FoldData(Fold("t", ("31",), "29"), np.zeros((3, 2)), np.zeros((5, 2)), ws, np.zeros((len(ws), 2)))


def test_evaluate_fold_counts():
    r = evaluate_fold(Const([2, 0.5, 3, 0.1]), _fd([False, False, True, True]))
    assert (r.fa_alarms, r.n_normal, r.fault_hits, r.n_fault) == (1, 2, 1, 2)
    assert r.missed == ["TCP +1"] and r.pr_auc == pytest.approx(0.75)


def test_summary_totals_pool_counts():
    a = FoldResult("a", 1, 10, 2, 2, 1.0, 1.0, [])
    b = FoldResult("b", 9, 30, 1, 2, 0.5, 0.5, ["x"])
    m = summary_metrics([a, b])
    assert m["total/fa_rate"] == 0.25 and m["total/recall"] == 0.75 and m["a/fa_rate"] == 0.1
