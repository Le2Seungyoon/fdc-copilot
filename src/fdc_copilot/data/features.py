"""Wafer summary features.

EV block (default): per recipe step, mean and std of each engineering sensor.
OES and RFM blocks (H15): mean and std of each channel over the whole trace, since OES has no
time axis. Blocks are concatenated in the order given; EV always comes first so that column
indices from FEATURE_NAMES / FEATURE_SENSOR stay valid for the EV part.
"""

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

BLOCKS: tuple[str, ...] = ("ev", "oes", "rfm")
DEFAULT_BLOCKS: tuple[str, ...] = ("ev",)


def wafer_summary(w: Wafer, steps: tuple[int, ...] = STEPS) -> np.ndarray:
    out = []
    for step in steps:
        rows = w.trace[w.trace[:, 1] == step][:, _COLS]
        if len(rows) == 0:
            raise ValueError(f"{w.name}: step {step} missing")
        out += [rows.mean(0), rows.std(0)]
    return np.concatenate(out)


def _trace_summary(w: Wafer, block: str) -> np.ndarray:
    t = getattr(w, block)
    if t is None:
        raise ValueError(f"{w.name}: no {block} trace attached (see data.spectra.attach)")
    return np.concatenate([t.mean(0), t.std(0)])


def block_summary(w: Wafer, blocks: Sequence[str] = DEFAULT_BLOCKS) -> np.ndarray:
    if bad := [b for b in blocks if b not in BLOCKS]:
        raise ValueError(f"unknown feature blocks {bad}; choose from {BLOCKS}")
    if blocks[0] != "ev":
        raise ValueError("the EV block must come first")
    return np.concatenate([wafer_summary(w) if b == "ev" else _trace_summary(w, b) for b in blocks])


def summary_matrix(ws: Sequence[Wafer], blocks: Sequence[str] = DEFAULT_BLOCKS) -> np.ndarray:
    return np.vstack([block_summary(w, blocks) for w in ws])


def parse_blocks(spec: str) -> tuple[str, ...]:
    """'ev+oes+rfm' -> ('ev', 'oes', 'rfm')."""
    return tuple(spec.split("+"))


BLOCK_WIDTH: dict[str, int] = {"ev": len(FEATURE_NAMES), "oes": 2 * 129, "rfm": 2 * 70}


def block_slices(blocks: Sequence[str]) -> dict[str, slice]:
    out, start = {}, 0
    for b in blocks:
        out[b] = slice(start, start + BLOCK_WIDTH[b])
        start += BLOCK_WIDTH[b]
    return out


def blocks_for_width(n: int) -> tuple[str, ...]:
    """Feature set of a summary matrix from its width (every EV-first combination has a distinct width)."""
    for extra in ((), ("oes",), ("rfm",), ("oes", "rfm")):
        blocks = ("ev", *extra)
        if sum(BLOCK_WIDTH[b] for b in blocks) == n:
            return blocks
    raise ValueError(f"no feature set has {n} columns")
