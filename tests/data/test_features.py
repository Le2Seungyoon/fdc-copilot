import numpy as np
import pytest

from fdc_copilot.data.features import FEATURE_NAMES, FEATURE_SENSOR, summary_matrix, wafer_summary
from fdc_copilot.data.lam import SENSORS, VARIABLES, Wafer, load_lam


def test_names_layout():
    assert len(FEATURE_NAMES) == 76
    assert FEATURE_NAMES[0] == f"{SENSORS[0]}|s4|mean"
    assert FEATURE_NAMES[19] == f"{SENSORS[0]}|s4|std"
    assert FEATURE_NAMES[38] == f"{SENSORS[0]}|s5|mean"
    assert list(FEATURE_SENSOR[:19]) == list(SENSORS)


def test_summary_values():
    tr = np.zeros((6, 21))
    tr[:, 1] = [4, 4, 4, 5, 5, 5]
    vat = VARIABLES.index("Vat Valve")
    tr[:, vat] = [1, 2, 3, 10, 10, 10]
    x = wafer_summary(Wafer("l2901", "29", 1, None, tr))
    assert x[FEATURE_NAMES.index("Vat Valve|s4|mean")] == 2.0
    assert x[FEATURE_NAMES.index("Vat Valve|s5|std")] == 0.0


def test_missing_step_raises():
    tr = np.zeros((3, 21))
    tr[:, 1] = 4
    with pytest.raises(ValueError, match="l2901: step 5 missing"):
        wafer_summary(Wafer("l2901", "29", 1, None, tr))


def test_real_data_shape(lam_path):
    X = summary_matrix(load_lam(lam_path))
    assert X.shape == (128, 76) and np.isfinite(X).all()
