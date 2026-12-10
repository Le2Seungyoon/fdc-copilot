import numpy as np
import pytest

from fdc_copilot.data.lam import FAMILY_VARIABLE, SENSORS, VARIABLES, load_lam


def test_counts(lam_path):
    ws = load_lam(lam_path)
    normal = [w for w in ws if w.fault is None]
    faults = [w for w in ws if w.fault is not None]
    assert len(normal) == 107 and len(faults) == 21

    def per_exp(xs, e):
        return sum(w.experiment == e for w in xs)

    assert [per_exp(normal, e) for e in ("29", "31", "33")] == [34, 36, 37]
    assert [per_exp(faults, e) for e in ("29", "31", "33")] == [9, 6, 6]
    assert all(w.name != "l3125" for w in ws)


def test_variables_and_steps(lam_path):
    ws = load_lam(lam_path)
    assert len(VARIABLES) == 21 and len(SENSORS) == 19
    assert "Time" not in SENSORS and "Vat Valve" in SENSORS
    assert all(w.trace.shape[1] == 21 for w in ws)
    assert all(set(np.unique(w.trace[:, 1]).astype(int)) <= {4, 5} for w in ws)


def test_processing_order(lam_path):
    ws = load_lam(lam_path)
    for e in ("29", "31", "33"):
        orders = [w.order for w in ws if w.experiment == e]
        assert orders == sorted(orders)
    assert next(w for w in ws if w.name == "l2915").fault == "TCP +50"


def test_family_parsing(lam_path):
    fams = {w.family for w in load_lam(lam_path) if w.fault}
    assert fams == {"TCP", "RF", "Pr", "Cl2", "BCl3", "He"}
    assert set(FAMILY_VARIABLE) == fams and set(FAMILY_VARIABLE.values()) <= set(SENSORS)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.mat"):
        load_lam(tmp_path / "nope.mat")
