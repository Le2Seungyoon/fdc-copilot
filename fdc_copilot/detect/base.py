"""Detector protocol shared by every rung of the detector ladder."""

from typing import Protocol

import numpy as np


class Detector(Protocol):
    name: str

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "Detector":
        """reference: normal wafers of past runs; calib: first normal wafers of the target run."""
        ...

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        """Score evaluation wafers in processing order; ratio to the control limit, > 1 is an alarm."""
        ...
