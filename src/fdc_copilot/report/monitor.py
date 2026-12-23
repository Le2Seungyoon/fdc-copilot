"""Export precomputed detection and verdicts for the read-only replay monitoring screen.

No fault labels go into the export: the screen shows what an operator would see.
"""

import json
from pathlib import Path

from fdc_copilot.verify.context import RunContext
from fdc_copilot.verify.tools import top_deviations

TEMPLATE = Path(__file__).with_name("monitor_template.html")
_KEEP = ("label", "layer", "families", "evidence")


def _load_verdicts(path: Path) -> dict[tuple[str, str], dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    tools = {k: [s["tool"] for s in r["steps"]] for k, r in d.get("agent_runs", {}).items()}
    out = {}
    for r in d["rows"]:
        v = {k: r.get(k) for k in _KEEP}
        v["tools"] = tools.get(f"{r['fold']}|{r['wafer']}", [])
        out[(r["fold"], r["wafer"])] = v
    return out


def export_monitor(contexts: dict[str, RunContext], verdict_files: dict[str, Path]) -> dict:
    verdicts = {name: _load_verdicts(p) for name, p in verdict_files.items()}
    folds = []
    for fold, ctx in contexts.items():
        wafers = []
        for i, w in enumerate(ctx.run):
            alarm = bool(not ctx.is_calib[i] and ctx.score[i] > 1)
            wafers.append({
                "name": w.name,
                "order": w.order,
                "calib": bool(ctx.is_calib[i]),
                "score": round(float(ctx.score[i]), 3),
                "alarm": alarm,
                "top": [s["sensor"] for s in top_deviations(ctx, w.name, 3)["sensors"]],
                "verdicts": {n: (v.get((fold, w.name)) if alarm else None) for n, v in verdicts.items()},
            })
        folds.append({"fold": fold, "run": ctx.fold.target_run, "limit": 1.0, "wafers": wafers})
    return {"folds": folds, "verifiers": list(verdict_files)}


def _safe_json(data: dict) -> str:
    s = json.dumps(data, ensure_ascii=False)
    return s.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def render_html(data: dict) -> str:
    return TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/{}", _safe_json(data))
