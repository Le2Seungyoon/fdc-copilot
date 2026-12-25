import pytest

from fdc_copilot.evaluation.verification import evaluate_verification, verify_summary
from fdc_copilot.verify.verdict import Verdict


def _all(ctx, label):
    return {w: Verdict(w, label, 0.5, [], ["test"], "L1") for w in ctx.candidates()}


def test_all_false_removes_every_alarm(ctx):
    r = evaluate_verification(ctx, _all(ctx, "False"))
    assert r.post_fa == 0
    assert r.missed == r.detected_faults == 6
    assert r.final_hits == 0


def test_all_uncertain_keeps_alarms(ctx):
    r = evaluate_verification(ctx, _all(ctx, "Uncertain"))
    assert r.post_fa == r.front_fa == 11
    assert r.missed == 0 and r.n_uncertain == 17


def test_missing_verdict_raises(ctx):
    v = _all(ctx, "True")
    dropped = ctx.candidates()[3]
    del v[dropped]
    with pytest.raises(KeyError, match=dropped):
        evaluate_verification(ctx, v)


def test_summary_totals(ctx):
    a = evaluate_verification(ctx, _all(ctx, "True"))
    b = evaluate_verification(ctx, _all(ctx, "False"))
    m = verify_summary([a, b])
    assert m["total/post_fa_rate"] == pytest.approx((a.post_fa + b.post_fa) / (a.n_normal + b.n_normal))
    assert m["total/missed"] == 6
