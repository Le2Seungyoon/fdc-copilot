"""PCA monitor with Hotelling T2 and SPE (Q) statistics, implemented with numpy."""

import numpy as np


def safe_scale(mean: np.ndarray, std: np.ndarray, rel_floor: float = 0.0) -> np.ndarray:
    """Standard deviation with near-constant features set to 1 (no division blow-up).

    rel_floor > 0 also keeps each scale at least rel_floor * |mean|, so a feature that barely
    moved in the reference (e.g. a valve position) cannot turn a small shift into a huge z.
    """
    scale = np.array(std, dtype=float)
    scale[scale < 1e-6 * np.abs(mean) + 1e-9] = 1.0
    if rel_floor > 0:
        scale = np.maximum(scale, rel_floor * np.abs(mean))
    return scale


class PCAMonitor:
    """Fit on normal wafers; alarm when T2 or SPE exceeds its control limit.

    Limits come from leave-one-out scores by default: with fewer samples than
    features the in-sample SPE is near zero and would give limits far too tight.
    """

    def __init__(self, var_explained: float = 0.9, quantile: float = 0.99, loo_limits: bool = True,
                 rel_floor: float = 0.0):
        self.var_explained = var_explained
        self.quantile = quantile
        self.loo_limits = loo_limits
        self.rel_floor = rel_floor

    def fit(self, X: np.ndarray) -> "PCAMonitor":
        X = np.asarray(X, dtype=float)
        self._fit_model(X)
        if self.loo_limits:
            t2s, spes = [], []
            for i in range(len(X)):
                m = PCAMonitor(self.var_explained, loo_limits=False, rel_floor=self.rel_floor)
                m._fit_model(np.delete(X, i, axis=0))
                t2, spe = m.stats(X[i])
                t2s.append(t2[0])
                spes.append(spe[0])
        else:
            t2s, spes = self.stats(X)
        self.t2_limit_ = float(np.quantile(t2s, self.quantile))
        self.spe_limit_ = float(np.quantile(spes, self.quantile))
        return self

    def _fit_model(self, X: np.ndarray) -> None:
        self.mean_ = X.mean(0)
        self.scale_ = safe_scale(self.mean_, X.std(0), self.rel_floor)
        _, sv, vt = np.linalg.svd((X - self.mean_) / self.scale_, full_matrices=False)
        lam = sv**2 / (len(X) - 1)
        self.k_ = int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.var_explained) + 1)
        self.components_ = vt[: self.k_].T
        self.eigenvalues_ = lam[: self.k_]

    def _z(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(np.asarray(X, dtype=float)) - self.mean_) / self.scale_

    def stats(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z = self._z(X)
        t = z @ self.components_
        resid = z - t @ self.components_.T
        return (t**2 / self.eigenvalues_).sum(1), (resid**2).sum(1)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Ratio to the control limit: max(T2 / T2 limit, SPE / SPE limit); > 1 is an alarm."""
        t2, spe = self.stats(X)
        return np.maximum(t2 / self.t2_limit_, spe / self.spe_limit_)

    def alarm(self, X: np.ndarray) -> np.ndarray:
        t2, spe = self.stats(X)
        return (t2 > self.t2_limit_) | (spe > self.spe_limit_)

    def contributions(self, x: np.ndarray) -> dict[str, np.ndarray]:
        z = self._z(x)[0]
        t = z @ self.components_
        resid = z - t @ self.components_.T
        t2 = np.abs((self.components_ * (t / self.eigenvalues_)).sum(1) * z)
        return {"spe": resid**2, "t2": t2, "z": np.abs(z)}

    def recenter(self, new_mean: np.ndarray) -> None:
        self.mean_ = np.asarray(new_mean, dtype=float)
