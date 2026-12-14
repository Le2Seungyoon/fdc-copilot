"""Fold-level context for verification: the whole target run in order, plus the front-end detector."""

from dataclasses import dataclass

import numpy as np

from fdc_copilot.data.features import summary_matrix
from fdc_copilot.data.lam import Wafer
from fdc_copilot.data.split import N_CALIB, Fold
from fdc_copilot.detect.pca import PCAMonitor
from fdc_copilot.detect.pyod_scan import PYOD_CANDIDATES
from fdc_copilot.detect.statistical import PCARecenter

ML_DETECTORS: dict[str, str] = {"knn": "knn-default", "ecod": "ecod-default"}


@dataclass
class RunContext:
    fold: Fold
    run: list[Wafer]
    X_run: np.ndarray
    is_calib: np.ndarray
    monitor: PCAMonitor
    score: np.ndarray
    ml: dict[str, np.ndarray]

    def index(self, wafer: str) -> int:
        for i, w in enumerate(self.run):
            if w.name == wafer:
                return i
        raise KeyError(f"wafer {wafer} is not in run {self.fold.target_run}")

    def candidates(self) -> list[str]:
        return [w.name for w, c, s in zip(self.run, self.is_calib, self.score) if not c and s > 1]


def build_context(ws: list[Wafer], fold: Fold, n_calib: int = N_CALIB) -> RunContext:
    reference = summary_matrix([w for w in ws if w.experiment in fold.reference_runs and w.fault is None])
    run = sorted((w for w in ws if w.experiment == fold.target_run), key=lambda w: w.order)
    calib_names = {w.name for w in [w for w in run if w.fault is None][:n_calib]}
    is_calib = np.array([w.name in calib_names for w in run])
    X_run = summary_matrix(run)
    calib = X_run[is_calib]
    front = PCARecenter().fit(reference, calib)
    ml = {k: PYOD_CANDIDATES[v]().fit(reference, calib).score(X_run) for k, v in ML_DETECTORS.items()}
    return RunContext(fold, run, X_run, is_calib, front.monitor_, front.score(X_run), ml)
