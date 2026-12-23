"""Rule-based verifier (baseline B): the agent's tools chained in a fixed order with fixed thresholds."""

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from fdc_copilot.config import ROOT

from fdc_copilot.verify.context import RunContext
from fdc_copilot.verify.tools import detection_summary, loop_match, recent_context, rescore_recent
from fdc_copilot.verify.verdict import Verdict


@dataclass(frozen=True)
class RuleParams:
    high_score: float = 6.0      # L1: front-end score this far over the limit is a fault
    recent_n: int = 10           # L2: how many earlier wafers form the recent baseline
    drift_rescore: float = 1.0   # L2: rescored on recent wafers at or below this -> condition change
    drift_cosine: float = 0.5    # L2: ... and moving in the same direction as the recent wafers
    loop_min: float = 1.0        # L3: loop-signature match needed to call it a fault

    def to_dict(self) -> dict:
        return asdict(self)


RULE_CONFIG = ROOT / "configs" / "rule_b.yaml"


def load_rule_params(path: Path = RULE_CONFIG) -> RuleParams:
    """The frozen rule-v1 parameters (chosen on dev folds, H02)."""
    return RuleParams(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def rule_verify(ctx: RunContext, wafer: str, p: RuleParams = RuleParams()) -> Verdict:
    d = detection_summary(ctx, wafer)
    if d["score"] >= p.high_score:
        return Verdict(wafer, "True", 0.9, [], [f"detection_summary: score {d['score']} >= {p.high_score}"], "L1")
    ev = [f"detection_summary: score {d['score']} < {p.high_score}"]

    r = rescore_recent(ctx, wafer, p.recent_n)
    c = recent_context(ctx, wafer, p.recent_n)
    ev += [
        f"rescore_recent: score_recent {r['score_recent']} vs {p.drift_rescore} (n={r['n_recent']})",
        f"recent_context: direction_cosine {c['direction_cosine']} vs {p.drift_cosine}",
    ]
    if r["score_recent"] <= p.drift_rescore and c["direction_cosine"] >= p.drift_cosine:
        return Verdict(wafer, "False", 0.7, [], ev, "L2")

    m = loop_match(ctx, wafer)
    best = m["hypotheses"][0]
    ev.append(f"loop_match: top {m['top_sensors']} best {best['group']} score {best['score']} vs {p.loop_min}")
    if best["score"] >= p.loop_min:
        return Verdict(wafer, "True", 0.6, best["families"], ev, "L3")
    return Verdict(wafer, "Uncertain", 0.3, best["families"], ev, "L3")
