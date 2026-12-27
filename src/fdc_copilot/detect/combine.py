"""Detectors built from other detectors: OR-combination and a moving-window wrapper."""

from collections.abc import Callable

import numpy as np

from fdc_copilot.detect.base import Detector


class MaxOf:
    """Alarm when any member alarms: the score is the largest member score (each is a ratio to its own limit)."""

    def __init__(self, name: str, *makers: Callable[[], Detector]):
        self.name = name
        self.makers = makers

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "MaxOf":
        self.members_ = [make().fit(reference, calib) for make in self.makers]
        return self

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        return np.max([m.score(X_eval) for m in self.members_], axis=0)


class SoftVote:
    """Weighted geometric mean of member ratio-to-limit scores; > 1 is an alarm.

    Members are compared on the ratio scale (1 at each member's own limit): a member's ratio()
    is used when it has one (PyOD distances), else its score() (the PCA detectors are ratios
    already). A wafer one member flags far above its limit can outvote another member just
    under its limit, and the other way round, which hard AND/OR cannot do.
    """

    def __init__(self, name: str, makers: list[Callable[[], Detector]], weights: list[float] | None = None):
        self.name = name
        self.makers = makers
        w = np.ones(len(makers)) if weights is None else np.asarray(weights, dtype=float)
        self.weights = w / w.sum()

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "SoftVote":
        self.members_ = [make().fit(reference, calib) for make in self.makers]
        return self

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        logs = [np.log(np.maximum(getattr(m, "ratio", m.score)(X_eval), 1e-12)) for m in self.members_]
        return np.exp(np.tensordot(self.weights, np.array(logs), axes=1))


class Blockwise:
    """One copy of a detector per sensor block (EV, OES, RFM), combined on the ratio scale (H16).

    Each block is scored against its own limit, so a block with many features cannot drown the
    others the way it does when all blocks are concatenated (H15). The block layout is read from
    the matrix width. `block_scores` gives the per-block ratios: which sensor group is out of
    its normal range for a wafer.
    """

    def __init__(self, name: str, make: Callable[[], Detector], combine: str = "gmean"):
        if combine not in ("gmean", "max"):
            raise ValueError(f"combine must be gmean or max, got {combine!r}")
        self.name = name
        self.make = make
        self.combine = combine

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "Blockwise":
        from fdc_copilot.data.features import block_slices, blocks_for_width

        self.slices_ = block_slices(blocks_for_width(reference.shape[1]))
        self.members_ = {b: self.make().fit(reference[:, s], calib[:, s]) for b, s in self.slices_.items()}
        return self

    def block_scores(self, X_eval: np.ndarray) -> dict[str, np.ndarray]:
        X = np.atleast_2d(X_eval)
        return {b: getattr(m, "ratio", m.score)(X[:, self.slices_[b]]) for b, m in self.members_.items()}

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        s = np.array(list(self.block_scores(X_eval).values()))
        if self.combine == "max":
            return s.max(0)
        return np.exp(np.log(np.maximum(s, 1e-12)).mean(0))


class AdaptiveWindow:
    """Moving-window version of any detector, the same scheme as PCAAdaptive.

    The window starts as the reference shifted to the calibration mean plus the calibration
    wafers; each wafer the detector itself passes (score <= 1) is appended and the oldest row
    dropped, then the detector is refitted on the window. Labels are never used.
    """

    def __init__(self, name: str, make: Callable[[], Detector], window: int = 40):
        self.name = name
        self.make = make
        self.window = window

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "AdaptiveWindow":
        shifted = reference - reference.mean(0) + calib.mean(0)
        self.start_ = np.vstack([shifted, calib])[-self.window :]
        return self

    def _fit_on(self, win: np.ndarray) -> Detector:
        return self.make().fit(win, win)  # window is already centred on the current run: no extra shift

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        win = self.start_.copy()
        det = self._fit_on(win)
        out = []
        for x in np.atleast_2d(X_eval):
            s = float(det.score(x[None, :])[0])
            out.append(s)
            if s <= 1:
                win = np.vstack([win, x])[-self.window :]
                det = self._fit_on(win)
        return np.array(out)
