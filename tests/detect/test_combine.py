import numpy as np
import pytest

from fdc_copilot.detect.combine import AdaptiveWindow, MaxOf, SoftVote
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


def test_soft_vote_is_weighted_geometric_mean_of_ratios():
    rng = np.random.default_rng(2)
    R, X = rng.normal(size=(60, 8)), rng.normal(size=(10, 8))
    a = PCARecenter().fit(R, R[:5]).score(X)
    b = UnivariateZ().fit(R, R[:5]).score(X)
    sv = SoftVote("s", [PCARecenter, UnivariateZ], weights=[3, 1]).fit(R, R[:5]).score(X)
    np.testing.assert_allclose(sv, a**0.75 * b**0.25)


def test_pyod_ratio_alarms_with_score():
    from fdc_copilot.detect.pyod_scan import PYOD_CANDIDATES

    rng = np.random.default_rng(3)
    R, X = rng.normal(size=(80, 6)), rng.normal(size=(20, 6)) * 2
    d = PYOD_CANDIDATES["pca-mcd"]().fit(R, R[:5])
    np.testing.assert_array_equal(d.ratio(X) > 1, d.score(X) > 1)


def test_sensor_rule_watches_only_its_sensors():
    from fdc_copilot.data.features import FEATURE_NAMES, FEATURE_SENSOR
    from fdc_copilot.detect.statistical import SensorRule

    rng = np.random.default_rng(4)
    d = len(FEATURE_NAMES)
    R = rng.normal(100, 1, size=(80, d))
    X = np.repeat(R[:1], 3, axis=0)
    rf = np.where(FEATURE_SENSOR == "RF Load")[0][0]
    other = np.where(FEATURE_SENSOR != "RF Load")[0][0]
    X[1, rf] += 20
    X[2, other] += 20
    s = SensorRule("r", ("RF Load",), c=1.5).fit(R, R[:5]).score(X)
    assert s[1] > 1 and s[2] < s[1] and s[2] == s[0]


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


def test_blockwise_scores_each_block_against_its_own_limit():
    from fdc_copilot.data.features import BLOCK_WIDTH
    from fdc_copilot.detect.combine import Blockwise
    from fdc_copilot.detect.statistical import UnivariateZ

    rng = np.random.default_rng(0)
    n = BLOCK_WIDTH["ev"] + BLOCK_WIDTH["rfm"]
    R = rng.normal(size=(80, n))
    X = rng.normal(size=(4, n))
    X[0, BLOCK_WIDTH["ev"] + 3] += 40  # an RFM-only excursion
    for comb in ("gmean", "max"):
        det = Blockwise("b", UnivariateZ, combine=comb).fit(R, R[:5])
        bs = det.block_scores(X)
        assert set(bs) == {"ev", "rfm"}
        assert bs["rfm"][0] > 1 >= bs["ev"][0]
        assert det.score(X)[0] > 1
    with pytest.raises(ValueError):
        Blockwise("b", UnivariateZ).fit(R[:, :10], R[:5, :10])
