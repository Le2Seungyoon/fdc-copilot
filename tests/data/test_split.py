from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import RUNS, fold_data, folds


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


def test_each_run_is_target_once_and_never_its_own_reference():
    fs = folds()
    assert sorted(f.target_run for f in fs) == sorted(RUNS)
    assert all(f.target_run not in f.reference_runs and len(f.reference_runs) == 2 for f in fs)
