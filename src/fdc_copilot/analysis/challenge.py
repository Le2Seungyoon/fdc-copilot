"""Reproduce the two challenge findings on the LAM data.

1. Run conditions shift: a baseline from other runs alarms on almost every normal wafer.
2. Controller compensation: the faulted variable is rarely the top contributor.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from fdc_copilot.data.features import FEATURE_SENSOR, summary_matrix
from fdc_copilot.data.lam import FAMILY_VARIABLE, SENSORS, Wafer
from fdc_copilot.detect.pca import PCAMonitor

EXPERIMENTS: tuple[str, ...] = ("29", "31", "33")
# Runs behind docs/analysis/fault_responses_dev.md and the agent's etch knowledge (written before
# run 33 joined the folds); kept so those documents can be regenerated as they were.
DEV_RUNS: tuple[str, ...] = ("29", "31")


@dataclass
class ScenarioResult:
    name: str
    fa_alarms: int = 0
    fa_total: int = 0
    fault_hits: int = 0
    fault_total: int = 0

    @property
    def fa_rate(self) -> float:
        return self.fa_alarms / self.fa_total

    @property
    def recall(self) -> float:
        return self.fault_hits / self.fault_total

    def add(self, normal_alarms: np.ndarray, fault_alarms: np.ndarray) -> None:
        self.fa_alarms += int(np.sum(normal_alarms))
        self.fa_total += len(normal_alarms)
        self.fault_hits += int(np.sum(fault_alarms))
        self.fault_total += len(fault_alarms)


def _split(ws: list[Wafer]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    normals = {e: summary_matrix([w for w in ws if w.experiment == e and w.fault is None]) for e in EXPERIMENTS}
    faults = {e: summary_matrix([w for w in ws if w.experiment == e and w.fault]) for e in EXPERIMENTS}
    return normals, faults


def run_scenarios(ws: list[Wafer], n_recenter: int = 5) -> dict[str, ScenarioResult]:
    normals, faults = _split(ws)
    res = {k: ScenarioResult(k) for k in ("static", "same_run", "recenter")}
    for e in EXPERIMENTS:
        others = np.vstack([normals[o] for o in EXPERIMENTS if o != e])
        Xn, Xf = normals[e], faults[e]

        static = PCAMonitor().fit(others)
        res["static"].add(static.alarm(Xn), static.alarm(Xf))

        loo = [PCAMonitor().fit(np.delete(Xn, i, axis=0)).alarm(Xn[i])[0] for i in range(len(Xn))]
        res["same_run"].add(np.array(loo), PCAMonitor().fit(Xn).alarm(Xf))

        static.recenter(Xn[:n_recenter].mean(0))
        res["recenter"].add(static.alarm(Xn[n_recenter:]), static.alarm(Xf))
    return res


def variable_ranks(m: PCAMonitor, x: np.ndarray) -> dict[str, list[str]]:
    ranks = {}
    for kind, c in m.contributions(x).items():
        per_sensor = {s: c[FEATURE_SENSOR == s].sum() for s in SENSORS}
        ranks[kind] = sorted(SENSORS, key=lambda s: -per_sensor[s])
    return ranks


def top1_cause_hits(ws: list[Wafer], runs: tuple[str, ...] = DEV_RUNS) -> dict[str, int]:
    normals, _ = _split(ws)
    hits = {"spe": 0, "t2": 0, "z": 0}
    for e in runs:
        m = PCAMonitor().fit(normals[e])
        for w in (w for w in ws if w.experiment == e and w.fault):
            ranks = variable_ranks(m, summary_matrix([w])[0])
            for kind in hits:
                hits[kind] += ranks[kind][0] == FAMILY_VARIABLE[w.family]
    return hits


def response_table(ws: list[Wafer], top: int = 3, runs: tuple[str, ...] = DEV_RUNS) -> list[dict]:
    """Per fault: which sensors moved most, against a same-run normal baseline.

    Defaults to dev runs so nothing derived from it sees the test run unless asked.
    """
    normals, _ = _split(ws)
    rows = []
    for e in runs:
        m = PCAMonitor().fit(normals[e])
        for w in (w for w in ws if w.experiment == e and w.fault):
            x = summary_matrix([w])[0]
            ranks = variable_ranks(m, x)
            rows.append({
                "wafer": w.name,
                "fault": w.fault,
                "family": w.family,
                "detected": bool(m.alarm(x)[0]),
                "top_z": ranks["z"][:top],
                "top_spe": ranks["spe"][:top],
                "faulted_rank_z": ranks["z"].index(FAMILY_VARIABLE[w.family]) + 1,
            })
    return rows


def family_responders(rows: list[dict]) -> dict[str, Counter]:
    out: dict[str, Counter] = {}
    for r in rows:
        out.setdefault(r["family"], Counter()).update(r["top_z"])
    return out
