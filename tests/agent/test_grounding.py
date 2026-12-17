from fdc_copilot.agent.grounding import numbers, ungrounded


def test_numbers_skip_names():
    assert numbers("Cl2 and L2 at s4: score 12.6, z -3.25") == [12.6, -3.25]


def test_ungrounded_flags_invented_value():
    ev = ["detection_summary: score 12.6", "top_deviations: Pressure z 9.9"]
    outs = [{"score": 12.6}, {"sensors": [{"abs_z": 4.1}]}]
    assert ungrounded(ev, outs) == ["9.9"]


def test_zero_and_one_are_free():
    assert ungrounded(["rescore_recent: below 1 and above 0"], [{}]) == []
