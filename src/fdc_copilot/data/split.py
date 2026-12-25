"""Leave-one-run-out over all three runs (29, 31, 33): three folds.

Each fold builds on the normal wafers of the other two runs and evaluates the remaining run in
processing order. The first N_CALIB normal wafers of the target run are treated as known-normal
calibration wafers (re-qualification after maintenance) and never evaluated.
"""

from dataclasses import dataclass

import numpy as np

from fdc_copilot.data.features import summary_matrix
from fdc_copilot.data.lam import Wafer

RUNS: tuple[str, ...] = ("29", "31", "33")
N_CALIB = 5
PROTOCOL = "loro3-v1"  # wandb group protocol name and results sub-directory


@dataclass(frozen=True)
class Fold:
    name: str
    reference_runs: tuple[str, ...]
    target_run: str


@dataclass
class FoldData:
    fold: Fold
    reference: np.ndarray
    calib: np.ndarray
    eval_wafers: list[Wafer]
    X_eval: np.ndarray

    @property
    def is_fault(self) -> np.ndarray:
        return np.array([w.fault is not None for w in self.eval_wafers])


def folds() -> list[Fold]:
    out = []
    for target in RUNS:
        ref = tuple(r for r in RUNS if r != target)
        out.append(Fold(f"{'+'.join(ref)}->{target}", ref, target))
    return out


def fold_data(ws: list[Wafer], fold: Fold, n_calib: int = N_CALIB) -> FoldData:
    reference = [w for w in ws if w.experiment in fold.reference_runs and w.fault is None]
    target = sorted((w for w in ws if w.experiment == fold.target_run), key=lambda w: w.order)
    calib = [w for w in target if w.fault is None][:n_calib]
    calib_names = {w.name for w in calib}
    eval_wafers = [w for w in target if w.name not in calib_names]
    return FoldData(fold, summary_matrix(reference), summary_matrix(calib), eval_wafers, summary_matrix(eval_wafers))
