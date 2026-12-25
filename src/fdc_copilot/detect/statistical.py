"""Statistical rungs: univariate floor, static / recentered / adaptive PCA."""

import numpy as np

from fdc_copilot.detect.pca import PCAMonitor, safe_scale


class UnivariateZ:
    """Floor: largest |z| over features, centred on the calibration wafers."""

    name = "univariate-zscore"

    def __init__(self, quantile: float = 0.99, rel_floor: float = 0.0):
        self.quantile = quantile
        self.rel_floor = rel_floor

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "UnivariateZ":
        ref_mean = reference.mean(0)
        self.scale_ = safe_scale(ref_mean, reference.std(0), self.rel_floor)
        self.limit_ = float(np.quantile(np.abs((reference - ref_mean) / self.scale_).max(1), self.quantile))
        self.center_ = calib.mean(0)
        return self

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        return np.abs((np.atleast_2d(X_eval) - self.center_) / self.scale_).max(1) / self.limit_


class PCAStatic:
    """PCA T2/SPE fitted on past runs only; ignores the new run's calibration wafers."""

    name = "pca-static"

    def __init__(self, rel_floor: float = 0.0):
        self.rel_floor = rel_floor

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "PCAStatic":
        self.monitor_ = PCAMonitor(rel_floor=self.rel_floor).fit(reference)
        return self

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        return self.monitor_.score(X_eval)


class PCARecenter(PCAStatic):
    """PCA on past runs with the mean moved to the new run's calibration wafers (front-end detector)."""

    name = "pca-recenter"

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "PCARecenter":
        super().fit(reference, calib)
        self.monitor_.recenter(calib.mean(0))
        return self


class PCAAdaptive:
    """Moving-window PCA (baseline A): refits on wafers it judged normal, never on labels.

    The window starts as the reference shifted to the calibration mean plus the calibration
    wafers; each non-alarmed evaluation wafer is appended and the oldest row dropped.
    """

    name = "pca-adaptive"

    def __init__(self, window: int = 40, rel_floor: float = 0.0):
        self.window = window
        self.rel_floor = rel_floor

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "PCAAdaptive":
        shifted = reference - reference.mean(0) + calib.mean(0)
        self.start_ = np.vstack([shifted, calib])[-self.window :]
        return self

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        win = self.start_.copy()
        monitor = PCAMonitor(rel_floor=self.rel_floor).fit(win)
        out = []
        for x in np.atleast_2d(X_eval):
            s = float(monitor.score(x)[0])
            out.append(s)
            if s <= 1:
                win = np.vstack([win, x])[-self.window :]
                monitor = PCAMonitor(rel_floor=self.rel_floor).fit(win)
        return np.array(out)
