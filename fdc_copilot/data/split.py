"""Time-ordered split: build on past runs, test on the run that arrives next.

Dev runs 29 and 31 (two leave-one-run-out folds); test run 33, opened only once the
configuration is frozen. The first N_CALIB normal wafers of the target run are treated
as known-normal calibration wafers (re-qualification after maintenance) and never evaluated.
"""

from dataclasses import dataclass

import numpy as np

from fdc_copilot.data.features import summary_matrix
from fdc_copilot.data.lam import Wafer

DEV_RUNS: tuple[str, ...] = ("29", "31")
TEST_RUN = "33"
N_CALIB = 5
PROTOCOL: dict[str, str] = {"dev": "dev-loro-v1", "test": "test-v1"}  # wandb group protocol names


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


def dev_folds() -> list[Fold]:
    return [Fold("31->29", ("31",), "29"), Fold("29->31", ("29",), "31")]


def test_fold() -> Fold:
    return Fold("29+31->33", DEV_RUNS, TEST_RUN)


test_fold.__test__ = False  # not a pytest test despite the name


def fold_data(ws: list[Wafer], fold: Fold, n_calib: int = N_CALIB) -> FoldData:
    reference = [w for w in ws if w.experiment in fold.reference_runs and w.fault is None]
    target = sorted((w for w in ws if w.experiment == fold.target_run), key=lambda w: w.order)
    calib = [w for w in target if w.fault is None][:n_calib]
    calib_names = {w.name for w in calib}
    eval_wafers = [w for w in target if w.name not in calib_names]
    return FoldData(fold, summary_matrix(reference), summary_matrix(calib), eval_wafers, summary_matrix(eval_wafers))
