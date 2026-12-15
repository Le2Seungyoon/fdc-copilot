"""Deterministic verification tools shared by the rule verifier (B) and the agent (C).

Every tool takes the fold context and a wafer name and returns a JSON-serialisable dict of
numbers and short names. No tool returns fault labels, and L2 tools look only at wafers that
came earlier in the same run, without their labels or earlier verdicts.
"""

import copy
import re

import numpy as np

from fdc_copilot.config import ROOT

from fdc_copilot.data.features import FEATURE_NAMES, FEATURE_SENSOR
from fdc_copilot.data.lam import SENSORS
from fdc_copilot.verify.context import RunContext


def _r(x: float) -> float:
    return round(float(x), 3)


def _x(ctx: RunContext, wafer: str) -> np.ndarray:
    return ctx.X_run[ctx.index(wafer)]


# --- L1: this wafer's data -------------------------------------------------------------------

def detection_summary(ctx: RunContext, wafer: str) -> dict:
    """Front-end PCA result: score (ratio to limit), T2 and SPE with their control limits."""
    t2, spe = ctx.monitor.stats(_x(ctx, wafer))
    score = ctx.score[ctx.index(wafer)]
    return {
        "wafer": wafer,
        "score": _r(score),
        "t2": _r(t2[0]),
        "t2_limit": _r(ctx.monitor.t2_limit_),
        "spe": _r(spe[0]),
        "spe_limit": _r(ctx.monitor.spe_limit_),
        "alarm": bool(score > 1),
    }


def top_deviations(ctx: RunContext, wafer: str, k: int = 5) -> dict:
    """Sensors ranked by their largest abs z over step/stat features (centred on calibration wafers)."""
    z = ctx.monitor.contributions(_x(ctx, wafer))["z"]
    rows = []
    for s in SENSORS:
        idx = np.flatnonzero(FEATURE_SENSOR == s)
        j = idx[np.argmax(z[idx])]
        rows.append({"sensor": s, "abs_z": _r(z[j]), "feature": FEATURE_NAMES[j]})
    rows.sort(key=lambda r: -r["abs_z"])
    return {"wafer": wafer, "sensors": rows[:k]}


def other_detectors(ctx: RunContext, wafer: str) -> dict:
    """ML detector scores (ratio to their own limits; > 1 means that detector alarms too)."""
    i = ctx.index(wafer)
    scores = {k: _r(v[i]) for k, v in ctx.ml.items()}
    return {"wafer": wafer, **scores, "alarms": [k for k, v in scores.items() if v > 1]}


# --- L2: context of the same run ---------------------------------------------------------------

def _recent(ctx: RunContext, wafer: str, n: int) -> tuple[int, np.ndarray]:
    i = ctx.index(wafer)
    idx = np.arange(max(0, i - n), i)
    if len(idx) == 0:
        raise ValueError(f"no earlier wafer before {wafer} in run {ctx.fold.target_run}")
    return i, idx


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return 0.0 if na < 1e-12 or nb < 1e-12 else float(a @ b / (na * nb))


def recent_context(ctx: RunContext, wafer: str, n: int = 10) -> dict:
    """Did the recent wafers move with this one (condition change) or is this wafer alone?"""
    i, idx = _recent(ctx, wafer, n)
    z_i = ctx.monitor._z(ctx.X_run[i])[0]
    z_recent = ctx.monitor._z(ctx.X_run[idx])
    m = np.median(z_recent, axis=0)
    spread = float(np.median(np.linalg.norm(z_recent - m, axis=1)))
    isolation = float(np.linalg.norm(z_i - m)) / max(spread, 1e-12)
    return {
        "wafer": wafer,
        "n_recent": len(idx),
        "recent_alarm_rate": _r(np.mean(ctx.score[idx] > 1)),
        "direction_cosine": _r(_cosine(z_i, m)),
        "isolation": _r(min(isolation, 1e6)),
    }


def rescore_recent(ctx: RunContext, wafer: str, n: int = 10) -> dict:
    """Front-end score again, with the centre moved to the median of the recent wafers."""
    i, idx = _recent(ctx, wafer, n)
    m = copy.deepcopy(ctx.monitor)
    m.recenter(np.median(ctx.X_run[idx], axis=0))
    return {
        "wafer": wafer,
        "n_recent": len(idx),
        "score_front": _r(ctx.score[i]),
        "score_recent": _r(m.score(ctx.X_run[i])[0]),
    }


# --- L3: interpretation ------------------------------------------------------------------------

KNOWLEDGE_DOC = ROOT / "docs" / "domain" / "etch_knowledge.md"

# Compensation-loop signatures from docs/domain/etch_knowledge.md section 2 (hypotheses).
LOOP_SIGNATURES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "pressure-flow": (("Pr", "Cl2", "BCl3"), ("Vat Valve", "Pressure")),
    "TCP": (("TCP",), ("Endpt A", "RF Load", "TCP Tuner", "TCP Load")),
    "RF": (("RF",), ("RF Load", "RF Impedance", "Vat Valve", "Pressure")),
    "He": (("He",), ("He Press",)),
}


def match_signatures(top_sensors: list[str]) -> list[dict]:
    """How well the top responding sensors match each compensation-loop signature."""
    out = []
    for group, (families, signature) in LOOP_SIGNATURES.items():
        matched = [s for s in top_sensors if s in signature]
        denom = max(min(len(top_sensors), len(signature)), 1)
        out.append({"group": group, "families": list(families), "matched": matched,
                    "score": _r(len(matched) / denom)})
    return sorted(out, key=lambda h: -h["score"])  # stable: ties keep the order above


def sensor_contributions(ctx: RunContext, wafer: str, k: int = 5) -> dict:
    """Per-sensor share of the SPE and T2 contributions, top k each."""
    out: dict = {"wafer": wafer}
    for kind, c in ctx.monitor.contributions(_x(ctx, wafer)).items():
        if kind == "z":
            continue
        per = {s: float(c[FEATURE_SENSOR == s].sum()) for s in SENSORS}
        total = sum(per.values()) or 1.0
        top = sorted(per.items(), key=lambda kv: -kv[1])[:k]
        out[kind] = [{"sensor": s, "share": _r(v / total)} for s, v in top]
    return out


def loop_match(ctx: RunContext, wafer: str, k: int = 3) -> dict:
    """Top k deviating sensors checked against the compensation-loop signatures."""
    top = [s["sensor"] for s in top_deviations(ctx, wafer, k)["sensors"]]
    return {"wafer": wafer, "top_sensors": top, "hypotheses": match_signatures(top)}


def _sections(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^(#{2,3} .+)$", text)
    return [(parts[i].lstrip("#").strip(), parts[i] + parts[i + 1]) for i in range(1, len(parts) - 1, 2)]


def knowledge_lookup(topic: str) -> dict:
    """Sections of the etch knowledge document whose heading mentions the topic."""
    sections = _sections(KNOWLEDGE_DOC.read_text(encoding="utf-8"))
    hits = [body.strip() for head, body in sections if topic.lower() in head.lower()]
    return {"topic": topic, "text": "\n\n".join(hits) if hits else None,
            "available": [head for head, _ in sections]}


TOOLS_L1 = (detection_summary, top_deviations, other_detectors)
TOOLS_L2 = (recent_context, rescore_recent)
TOOLS_L3 = (sensor_contributions, loop_match, knowledge_lookup)
