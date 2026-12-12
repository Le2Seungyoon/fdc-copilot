import numpy as np

from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import dev_folds, fold_data
from fdc_copilot.detect.statistical import PCAAdaptive, PCARecenter, PCAStatic, UnivariateZ


def test_recenter_matches_challenge_dev_folds(lam_path):
    ws = load_lam(lam_path)
    got = {}
    for f in dev_folds():
        fd = fold_data(ws, f)
        a = PCARecenter().fit(fd.reference, fd.calib).score(fd.X_eval) > 1
        got[f.name] = (int(a[~fd.is_fault].sum()), int(a[fd.is_fault].sum()))
    assert got == {"31->29": (5, 9), "29->31": (30, 6)}


def test_static_ignores_calib():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(40, 4))
    X = rng.normal(size=(5, 4))
    a = PCAStatic().fit(R, R[:5] + 100).score(X)
    b = PCAStatic().fit(R, R[:5]).score(X)
    assert np.allclose(a, b)


def test_univariate_flags_single_feature_spike():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(60, 4))
    x = np.zeros((1, 4))
    x[0, 2] = 10
    d = UnivariateZ().fit(R, R[:5])
    assert d.score(x)[0] > 1 and d.score(R[:5].mean(0, keepdims=True))[0] < 1


def test_adaptive_is_causal():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(40, 6))
    X = rng.normal(size=(12, 6))
    X2 = X.copy()
    X2[8:] += 50
    s1 = PCAAdaptive(window=30).fit(R, R[:5]).score(X)
    s2 = PCAAdaptive(window=30).fit(R, R[:5]).score(X2)
    assert np.allclose(s1[:8], s2[:8])


def test_adaptive_follows_slow_drift():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(40, 3))
    X = rng.normal(size=(60, 3)) + np.linspace(0, 4, 60)[:, None]
    ad = PCAAdaptive(window=30).fit(R, R[:5]).score(X) > 1
    rc = PCARecenter().fit(R, R[:5]).score(X) > 1
    assert ad.sum() < rc.sum()
