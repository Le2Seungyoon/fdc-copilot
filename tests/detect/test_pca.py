import numpy as np

from fdc_copilot.detect.pca import PCAMonitor


def test_inlier_vs_outlier():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    m = PCAMonitor().fit(X)
    assert m.alarm(rng.normal(size=(500, 5))).mean() < 0.05
    assert m.alarm(np.full(5, 8.0))[0]


def test_loo_limits_wider_when_n_lt_p():
    X = np.random.default_rng(0).normal(size=(30, 76))
    loo = PCAMonitor().fit(X)
    ins = PCAMonitor(loo_limits=False).fit(X)
    assert loo.spe_limit_ > ins.spe_limit_ * 2


def test_zero_variance_column_is_finite():
    X = np.random.default_rng(0).normal(size=(40, 4))
    X[:, 2] = 7.0
    m = PCAMonitor().fit(X)
    t2, spe = m.stats(X)
    assert np.isfinite(t2).all() and np.isfinite(spe).all() and m.scale_[2] == 1.0


def test_spe_contributions_sum_to_spe():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 6))
    m = PCAMonitor().fit(X)
    x = rng.normal(size=6)
    assert np.isclose(m.contributions(x)["spe"].sum(), m.stats(x)[1][0])


def test_recenter_moves_reference():
    X = np.random.default_rng(0).normal(size=(80, 3))
    m = PCAMonitor().fit(X)
    assert m.alarm(X.mean(0) + 10).all()
    m.recenter(X.mean(0) + 10)
    assert not m.alarm(X.mean(0) + 10).any()
