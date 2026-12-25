import numpy as np

from fdc_copilot.detect.combine import AdaptiveWindow, MaxOf
from fdc_copilot.detect.pca import safe_scale
from fdc_copilot.detect.registry import DETECTORS
from fdc_copilot.detect.statistical import PCARecenter, UnivariateZ


def test_scale_floor_only_raises_small_scales():
    mean = np.array([100.0, 100.0, 0.0])
    std = np.array([0.01, 5.0, 0.0])
    np.testing.assert_allclose(safe_scale(mean, std), [0.01, 5.0, 1.0])
    np.testing.assert_allclose(safe_scale(mean, std, rel_floor=0.003), [0.3, 5.0, 1.0])


def test_max_of_is_elementwise_max_of_members():
    rng = np.random.default_rng(0)
    R, X = rng.normal(size=(60, 8)), rng.normal(size=(10, 8))
    X[3, 2] += 8
    both = MaxOf("m", PCARecenter, UnivariateZ).fit(R, R[:5]).score(X)
    a = PCARecenter().fit(R, R[:5]).score(X)
    b = UnivariateZ().fit(R, R[:5]).score(X)
    np.testing.assert_allclose(both, np.maximum(a, b))


def test_adaptive_window_follows_a_slow_level_shift():
    rng = np.random.default_rng(1)
    R = rng.normal(size=(60, 6))
    drift = np.linspace(0, 4, 40)[:, None] * np.array([1, 0, 0, 0, 0, 0])
    X = rng.normal(size=(40, 6)) + drift
    fixed = PCARecenter().fit(R, R[:5]).score(X) > 1
    moving = AdaptiveWindow("w", PCARecenter, window=30).fit(R, R[:5]).score(X) > 1
    assert moving[20:].sum() < fixed[20:].sum()


def test_variants_run_on_fold(lam_path):
    from fdc_copilot.data.lam import load_lam
    from fdc_copilot.data.split import fold_data, folds

    fd = fold_data(load_lam(lam_path), folds()[2], preprocess="run-centered")
    for name in ("pca-recenter@floor0.3", "pca-mcd|maxz", "kpca@gamma0.1", "ocsvm@gamma0.01"):
        s = DETECTORS[name]().fit(fd.reference, fd.calib).score(fd.X_eval)
        assert s.shape == (len(fd.eval_wafers),) and np.isfinite(s).all(), name
