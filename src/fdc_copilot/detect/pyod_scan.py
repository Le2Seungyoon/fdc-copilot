"""PyOD one-class detectors behind the Detector protocol, used to scan general ML techniques.

Limits come from out-of-fold scores: with fewer wafers than features, in-sample scores
(kNN distance to itself, etc.) are optimistic and would make the limit too tight.
"""

from collections.abc import Callable

import numpy as np
from pyod.models.abod import ABOD
from pyod.models.copod import COPOD
from pyod.models.ecod import ECOD
from pyod.models.feature_bagging import FeatureBagging
from pyod.models.gmm import GMM
from pyod.models.hbos import HBOS
from pyod.models.iforest import IForest
from pyod.models.inne import INNE
from pyod.models.knn import KNN
from pyod.models.kpca import KPCA
from pyod.models.loda import LODA
from pyod.models.lof import LOF
from pyod.models.mcd import MCD
from pyod.models.ocsvm import OCSVM
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold

from fdc_copilot.detect.pca import safe_scale


class PyODDetector:
    def __init__(self, name: str, make: Callable, quantile: float = 0.99, n_splits: int = 5,
                 rel_floor: float = 0.0):
        self.name = name
        self.make = make
        self.quantile = quantile
        self.n_splits = n_splits
        self.rel_floor = rel_floor

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (np.atleast_2d(X) - self.mean_) / self.scale_

    def fit(self, reference: np.ndarray, calib: np.ndarray) -> "PyODDetector":
        self.mean_ = reference.mean(0)
        self.scale_ = safe_scale(self.mean_, reference.std(0), self.rel_floor)
        Z = self._standardize(reference)
        oof = np.empty(len(Z))
        for train, held in KFold(self.n_splits, shuffle=True, random_state=0).split(Z):
            oof[held] = self.make().fit(Z[train]).decision_function(Z[held])
        self.limit_ = float(np.quantile(oof, self.quantile))
        # Raw scores can be negative (IForest, OCSVM), so a plain ratio to the limit can flip.
        # Map limit -> 1 and the out-of-fold median -> 0 instead; monotone, > 1 exactly above the limit.
        self.spread_ = max(self.limit_ - float(np.median(oof)), 1e-12)
        self.model_ = self.make().fit(Z)
        self.shift_ = reference.mean(0) - calib.mean(0)
        return self

    def score(self, X_eval: np.ndarray) -> np.ndarray:
        return 1 + (self._raw(X_eval) - self.limit_) / self.spread_

    def _raw(self, X_eval: np.ndarray) -> np.ndarray:
        return self.model_.decision_function(self._standardize(np.atleast_2d(X_eval) + self.shift_))

    def ratio(self, X_eval: np.ndarray) -> np.ndarray:
        """Raw score / limit, for detectors whose raw score is a non-negative distance (e.g. pca-mcd).

        Same alarm (> 1) as score(), but on the ratio scale of the PCA detectors, so the two can be
        averaged. Not meaningful for raw scores that can be negative (IForest, OCSVM).
        """
        if self.limit_ <= 0:
            raise ValueError(f"{self.name}: ratio needs a positive limit, got {self.limit_}")
        return self._raw(X_eval) / self.limit_


class PCAMCD:
    """PCA down to 90% variance, then robust (MCD) Mahalanobis distance: a robust T2 without SPE.

    MCD needs more samples than dimensions; with ~70 wafers and 76 features it cannot run on
    the raw features.
    """

    def __init__(self, var_explained: float = 0.9, random_state: int = 0):
        self.var_explained = var_explained
        self.random_state = random_state

    def fit(self, X: np.ndarray) -> "PCAMCD":
        self.pca_ = PCA(n_components=self.var_explained, svd_solver="full").fit(X)
        self.mcd_ = MCD(random_state=self.random_state).fit(self.pca_.transform(X))
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.mcd_.decision_function(self.pca_.transform(X))


PYOD_CANDIDATES: dict[str, Callable[[], PyODDetector]] = {
    "iforest-default": lambda: PyODDetector("iforest-default", lambda: IForest(random_state=0)),
    "ocsvm-default": lambda: PyODDetector("ocsvm-default", OCSVM),
    "lof-default": lambda: PyODDetector("lof-default", LOF),
    "knn-default": lambda: PyODDetector("knn-default", KNN),
    "ecod-default": lambda: PyODDetector("ecod-default", ECOD),
    "copod-default": lambda: PyODDetector("copod-default", COPOD),
    "hbos-default": lambda: PyODDetector("hbos-default", HBOS),
    "kpca-default": lambda: PyODDetector("kpca-default", lambda: KPCA(random_state=0)),
    "gmm-default": lambda: PyODDetector("gmm-default", lambda: GMM(random_state=0)),
    "loda-default": lambda: PyODDetector("loda-default", lambda: LODA(random_state=0)),
    "inne-default": lambda: PyODDetector("inne-default", lambda: INNE(random_state=0)),
    "abod-default": lambda: PyODDetector("abod-default", ABOD),
    "pca-mcd": lambda: PyODDetector("pca-mcd", PCAMCD),
    "fbagging-lof": lambda: PyODDetector("fbagging-lof", lambda: FeatureBagging(random_state=0)),
}
