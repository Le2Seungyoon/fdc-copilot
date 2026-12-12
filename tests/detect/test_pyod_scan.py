import numpy as np

from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import dev_folds, fold_data
from fdc_copilot.detect.pyod_scan import PYOD_CANDIDATES, PyODDetector


def test_oof_limit_wider_than_in_sample():
    from pyod.models.knn import KNN

    R = np.random.default_rng(0).normal(size=(40, 76))
    d = PyODDetector("knn-default", KNN).fit(R, R[:5])
    in_sample = np.quantile(d.model_.decision_function(d._standardize(R)), 0.99)
    assert d.limit_ > in_sample


def test_all_candidates_run_on_fold(lam_path):
    fd = fold_data(load_lam(lam_path), dev_folds()[0])
    for name, make in PYOD_CANDIDATES.items():
        s = make().fit(fd.reference, fd.calib).score(fd.X_eval)
        assert s.shape == (len(fd.eval_wafers),) and np.isfinite(s).all(), name


class _Shifted:
    """Stand-in model whose scores are all negative: distance to the training mean minus 100."""

    def fit(self, Z):
        self.c = Z.mean(0)
        return self

    def decision_function(self, Z):
        return np.linalg.norm(Z - self.c, axis=1) - 100


def test_negative_scores_keep_alarm_direction():
    R = np.random.default_rng(0).normal(size=(60, 3))
    d = PyODDetector("shifted", _Shifted).fit(R, R[:5])
    far, near = d.score(R[:5].mean(0) + 10)[0], d.score(R[:5].mean(0))[0]
    assert far > 1 > near
