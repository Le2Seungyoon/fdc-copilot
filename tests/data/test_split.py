from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import dev_folds, fold_data, test_fold


def test_fold_sizes(lam_path):
    ws = load_lam(lam_path)
    sizes = {f.name: fold_data(ws, f) for f in dev_folds() + [test_fold()]}
    got = {
        k: (len(v.reference), len(v.calib), int((~v.is_fault).sum()), int(v.is_fault.sum()))
        for k, v in sizes.items()
    }
    assert got == {"31->29": (36, 5, 29, 9), "29->31": (34, 5, 31, 6), "29+31->33": (70, 5, 32, 6)}


def test_calib_not_in_eval_and_order(lam_path):
    ws = load_lam(lam_path)
    fd = fold_data(ws, test_fold())
    calib_names = [w.name for w in ws if w.experiment == "33" and w.fault is None][:5]
    assert not set(calib_names) & {w.name for w in fd.eval_wafers}
    assert [w.order for w in fd.eval_wafers] == sorted(w.order for w in fd.eval_wafers)
    assert all(w.experiment == "33" for w in fd.eval_wafers)


def test_dev_folds_never_touch_test_run():
    assert all("33" not in f.reference_runs + (f.target_run,) for f in dev_folds())
