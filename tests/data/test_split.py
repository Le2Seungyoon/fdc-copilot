import numpy as np
import pytest

from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import RUNS, center_runs, fold_data, folds


def test_fold_sizes(lam_path):
    ws = load_lam(lam_path)
    got = {
        f.name: (len(v.reference), len(v.calib), int((~v.is_fault).sum()), int(v.is_fault.sum()))
        for f in folds() for v in [fold_data(ws, f)]
    }
    assert got == {"31+33->29": (73, 5, 29, 9), "29+33->31": (71, 5, 31, 6), "29+31->33": (70, 5, 32, 6)}


def test_calib_not_in_eval_and_order(lam_path):
    ws = load_lam(lam_path)
    fd = fold_data(ws, folds()[2])
    calib_names = [w.name for w in ws if w.experiment == "33" and w.fault is None][:5]
    assert not set(calib_names) & {w.name for w in fd.eval_wafers}
    assert [w.order for w in fd.eval_wafers] == sorted(w.order for w in fd.eval_wafers)
    assert all(w.experiment == "33" for w in fd.eval_wafers)


def test_center_runs_removes_run_offsets_only():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0, 1, (20, 3)), rng.normal(5, 1, (20, 3))])
    runs = ["a"] * 20 + ["b"] * 20
    C = center_runs(X, runs)
    np.testing.assert_allclose(C[:20].mean(0), X.mean(0))
    np.testing.assert_allclose(C[20:].mean(0), X.mean(0))
    np.testing.assert_allclose(C[:20] - C[:20].mean(0), X[:20] - X[:20].mean(0))  # within-run spread kept
    assert C.std(0).max() < X.std(0).min()


def test_run_centered_fold_changes_reference_only(lam_path):
    ws = load_lam(lam_path)
    a, b = fold_data(ws, folds()[0]), fold_data(ws, folds()[0], preprocess="run-centered")
    np.testing.assert_array_equal(a.calib, b.calib)
    np.testing.assert_array_equal(a.X_eval, b.X_eval)
    np.testing.assert_allclose(a.reference.mean(0), b.reference.mean(0))
    assert not np.allclose(a.reference, b.reference)
    with pytest.raises(ValueError):
        fold_data(ws, folds()[0], preprocess="nope")


def test_each_run_is_target_once_and_never_its_own_reference():
    fs = folds()
    assert sorted(f.target_run for f in fs) == sorted(RUNS)
    assert all(f.target_run not in f.reference_runs and len(f.reference_runs) == 2 for f in fs)
