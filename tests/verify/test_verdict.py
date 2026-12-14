import pytest

from fdc_copilot.verify.verdict import Verdict


def _v(**kw):
    base = dict(wafer="l2915", label="False", confidence=0.7, families=["TCP"], evidence=["x"], layer="L2")
    base.update(kw)
    return Verdict(**base)


def test_valid_verdict_round_trips():
    d = _v().to_dict()
    assert d["label"] == "False" and d["families"] == ["TCP"] and d["layer"] == "L2"


def test_rejects_unknown_label():
    with pytest.raises(ValueError):
        _v(label="Maybe")


def test_rejects_unknown_family():
    with pytest.raises(ValueError):
        _v(families=["Etch"])


def test_rejects_bad_layer():
    with pytest.raises(ValueError):
        _v(layer="L4")


def test_rejects_bad_confidence():
    with pytest.raises(ValueError):
        _v(confidence=1.5)
