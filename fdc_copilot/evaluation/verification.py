"""Metrics after verification: false alarms left, detected faults wrongly cleared."""

import json
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fdc_copilot.data.lam import Wafer
from fdc_copilot.data.split import Fold
from fdc_copilot.verify.context import RunContext, build_context
from fdc_copilot.verify.verdict import Verdict


@dataclass
class VerifyResult:
    fold: str
    n_normal: int
    n_fault: int
    front_fa: int
    post_fa: int
    detected_faults: int
    missed: int
    final_hits: int
    n_uncertain: int
    uncertain_faults: int
    layers: dict[str, int]
    family_hits: int
    family_judged: int
    rows: list[dict]


def evaluate_verification(ctx: RunContext, verdicts: dict[str, Verdict],
                          only: list[str] | None = None) -> VerifyResult:
    """Uncertain counts as an alarm (it goes to a person). Every candidate needs a verdict.

    `only` restricts the candidates (smoke runs); rates over a subset are not comparable.
    """
    cands = ctx.candidates() if only is None else [w for w in ctx.candidates() if w in set(only)]
    missing = [w for w in cands if w not in verdicts]
    if missing:
        raise KeyError(f"no verdict for candidates: {', '.join(missing)}")
    evaluated = [w for w, c in zip(ctx.run, ctx.is_calib) if not c]
    rows, layers = [], Counter()
    post_fa = missed = final_hits = n_unc = unc_faults = fam_hits = fam_judged = front_fa = det = 0
    for name in cands:
        w = ctx.run[ctx.index(name)]
        v = verdicts[name]
        rows.append({"wafer": name, "fault": w.fault, "score": round(float(ctx.score[ctx.index(name)]), 3),
                     **v.to_dict()})
        layers[v.layer] += 1
        kept = v.label != "False"
        n_unc += v.label == "Uncertain"
        if w.fault is None:
            front_fa += 1
            post_fa += kept
        else:
            det += 1
            missed += not kept
            final_hits += kept
            unc_faults += v.label == "Uncertain"
            if v.families:
                fam_judged += 1
                fam_hits += v.families[0] == w.family
    return VerifyResult(
        fold=ctx.fold.name,
        n_normal=sum(w.fault is None for w in evaluated),
        n_fault=sum(w.fault is not None for w in evaluated),
        front_fa=front_fa, post_fa=post_fa, detected_faults=det, missed=missed, final_hits=final_hits,
        n_uncertain=n_unc, uncertain_faults=unc_faults, layers=dict(layers),
        family_hits=fam_hits, family_judged=fam_judged, rows=rows,
    )


def run_verification(verify: Callable[[RunContext, str], Verdict], ws: list[Wafer],
                     folds: list[Fold]) -> list[VerifyResult]:
    out = []
    for f in folds:
        ctx = build_context(ws, f)
        out.append(evaluate_verification(ctx, {w: verify(ctx, w) for w in ctx.candidates()}))
    return out


def verify_summary(results: list[VerifyResult]) -> dict[str, float]:
    m: dict[str, float] = {}
    for r in results:
        m[f"{r.fold}/post_fa_rate"] = r.post_fa / r.n_normal
        m[f"{r.fold}/missed"] = r.missed
    n_normal = sum(r.n_normal for r in results)
    n_cand = sum(r.front_fa + r.detected_faults for r in results)
    judged = sum(r.family_judged for r in results)
    m["total/front_fa_rate"] = sum(r.front_fa for r in results) / n_normal
    m["total/post_fa_rate"] = sum(r.post_fa for r in results) / n_normal
    m["total/missed"] = sum(r.missed for r in results)
    m["total/final_recall"] = sum(r.final_hits for r in results) / sum(r.n_fault for r in results)
    m["total/uncertain_rate"] = sum(r.n_uncertain for r in results) / max(n_cand, 1)
    m["total/family_acc"] = sum(r.family_hits for r in results) / judged if judged else 0.0
    return m


def write_results(path: Path, config: dict, results: list[VerifyResult], extra: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"fold": r.fold, **row} for r in results for row in r.rows]
    payload = {"params": config, "summary": verify_summary(results), "rows": rows, **(extra or {})}
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


def report(name: str, results: list[VerifyResult]) -> str:
    """One line per verifier: per fold front -> post false alarms, missed faults, totals."""
    parts = [f"{r.fold}: front FA {r.front_fa}/{r.n_normal} -> post FA {r.post_fa}/{r.n_normal}, "
             f"missed {r.missed}/{r.detected_faults}, uncertain {r.n_uncertain}" for r in results]
    m = verify_summary(results)
    return (f"{name:12} | " + " | ".join(parts)
            + f" | total post FA {m['total/post_fa_rate']:.3f} (front {m['total/front_fa_rate']:.3f}),"
              f" missed {int(m['total/missed'])}, recall {m['total/final_recall']:.3f}")
