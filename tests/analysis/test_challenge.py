from fdc_copilot.analysis.challenge import EXPERIMENTS, run_scenarios, top1_cause_hits
from fdc_copilot.data.lam import load_lam


def test_scenarios_reproduce_challenge(lam_path):
    r = run_scenarios(load_lam(lam_path))
    assert (r["static"].fa_alarms, r["static"].fa_total) == (106, 107)
    assert (r["static"].fault_hits, r["static"].fault_total) == (21, 21)
    assert (r["same_run"].fa_alarms, r["same_run"].fault_hits) == (5, 19)
    assert (r["recenter"].fa_alarms, r["recenter"].fa_total, r["recenter"].fault_hits) == (31, 92, 17)


def test_faulted_variable_rarely_top1(lam_path):
    assert top1_cause_hits(load_lam(lam_path), runs=EXPERIMENTS) == {"spe": 2, "t2": 2, "z": 2}
