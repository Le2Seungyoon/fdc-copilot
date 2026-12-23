"""Wafer summary features: per recipe step, mean and std of each sensor."""

from collections.abc import Sequence

import numpy as np

from fdc_copilot.data.lam import SENSORS, VARIABLES, Wafer

STEPS: tuple[int, ...] = (4, 5)
STATS: tuple[str, ...] = ("mean", "std")
FEATURE_NAMES: tuple[str, ...] = tuple(
    f"{s}|s{step}|{stat}" for step in STEPS for stat in STATS for s in SENSORS
)
FEATURE_SENSOR: np.ndarray = np.array([n.split("|")[0] for n in FEATURE_NAMES])
_COLS = [VARIABLES.index(s) for s in SENSORS]


def wafer_summary(w: Wafer, steps: tuple[int, ...] = STEPS) -> np.ndarray:
    out = []
    for step in steps:
        rows = w.trace[w.trace[:, 1] == step][:, _COLS]
        if len(rows) == 0:
            raise ValueError(f"{w.name}: step {step} missing")
        out += [rows.mean(0), rows.std(0)]
    return np.concatenate(out)


def summary_matrix(ws: Sequence[Wafer]) -> np.ndarray:
    return np.vstack([wafer_summary(w) for w in ws])
