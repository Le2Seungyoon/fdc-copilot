import numpy as np
import pytest

from fdc_copilot.data.split import fold_data, folds
from fdc_copilot.detect.statistical import PCARecenter
from fdc_copilot.evaluation.metrics import evaluate_fold
from fdc_copilot.verify.context import build_context


def test_run_holds_calib_then_order(ctx):
    orders = [w.order for w in ctx.run]
    assert orders == sorted(orders)
    assert ctx.is_calib.sum() == 5
    normals = [w.name for w in ctx.run if w.fault is None][:5]
    assert [w.name for w, c in zip(ctx.run, ctx.is_calib) if c] == normals


def test_front_score_matches_detector(ws, ctx):
    fd = fold_data(ws, ctx.fold)
    expected = PCARecenter().fit(fd.reference, fd.calib).score(fd.X_eval)
    assert np.allclose(ctx.score[~ctx.is_calib], expected)


@pytest.mark.parametrize("i,fa", [(0, 0), (1, 11), (2, 20)])
def test_candidate_normals_match_plan2(ws, i, fa):
    fold = folds()[i]
    c = build_context(ws, fold)
    normals = [w for w in c.candidates() if c.run[c.index(w)].fault is None]
    assert len(normals) == evaluate_fold(PCARecenter(), fold_data(ws, fold)).fa_alarms == fa


def test_index_unknown_wafer_raises(ctx):
    with pytest.raises(KeyError, match="l9999"):
        ctx.index("l9999")
