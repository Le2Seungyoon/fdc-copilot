import numpy as np
import pytest

from fdc_copilot.config import load_settings
from fdc_copilot.data.features import FEATURE_NAMES, parse_blocks, summary_matrix
from fdc_copilot.data.spectra import N_OES, N_RFM, attach, load_oes, load_rfm
from fdc_copilot.data.split import fold_data, folds

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def common(ws):
    s = load_settings()["lam_etch"]
    paths = [ROOT / s["oes_file"], ROOT / s["rfm_file"]]
    if not all(p.exists() for p in paths):
        pytest.skip("OES / RFM data not found")
    return attach(ws, load_oes(paths[0]), load_rfm(paths[1]))


def test_common_wafers(common):
    # 129 - (l2916, s3306, s3325 missing in OES; l2902, l2919 missing in RFM) - excluded l3125
    assert len(common) == 123
    faults = [w.name for w in common if w.fault]
    assert len(faults) == 20 and "l2916" not in faults and "l3320" in faults  # RF -12 kept in run 33 only
    assert {w.name for w in common}.isdisjoint({"l2902", "l2916", "l2919", "l3306", "l3325", "l3125"})


def test_traces_attached(common):
    assert all(w.oes.shape[1] == N_OES and w.rfm.shape[1] == N_RFM for w in common)
    assert all(len(w.oes) >= 30 and len(w.rfm) >= 20 for w in common)


def test_feature_blocks(common):
    n_ev = len(FEATURE_NAMES)
    X = summary_matrix(common[:3], parse_blocks("ev+oes+rfm"))
    assert X.shape == (3, n_ev + 2 * N_OES + 2 * N_RFM)
    # EV columns are unchanged by extra blocks
    np.testing.assert_array_equal(X[:, :n_ev], summary_matrix(common[:3]))
    with pytest.raises(ValueError):
        summary_matrix(common[:1], ("oes", "ev"))


def test_fold_data_blocks(common):
    fd = fold_data(common, folds()[0], preprocess="run-centered", blocks=("ev", "rfm"))
    assert fd.reference.shape[1] == fd.X_eval.shape[1] == len(FEATURE_NAMES) + 2 * N_RFM
    assert sum(fd.is_fault) == sum(w.fault is not None and w.experiment == "29" for w in common)
