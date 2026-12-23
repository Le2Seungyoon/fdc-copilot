"""Tool specs for the LLM and a dispatcher that binds every call to the alarmed wafer."""

import weave

from fdc_copilot.verify.context import RunContext
from fdc_copilot.verify.tools import TOOLS_L1, TOOLS_L2, TOOLS_L3

TOOL_LAYER: dict[str, str] = {
    **{t.__name__: "L1" for t in TOOLS_L1},
    **{t.__name__: "L2" for t in TOOLS_L2},
    **{t.__name__: "L3" for t in TOOLS_L3},
}


def trace_inputs(inputs: dict) -> dict:
    """What Weave records as op inputs: the fold name instead of the whole run (labels, later wafers)."""
    out = {}
    for k, v in inputs.items():
        if isinstance(v, RunContext):
            out[k] = {"fold": v.fold.name, "target_run": v.fold.target_run}
        elif k == "self" and hasattr(v, "backend"):
            out[k] = {"backend": getattr(v.backend, "name", "?"), "prompt_version": getattr(v, "prompt_version", None),
                      "max_steps": getattr(v, "max_steps", None)}
        else:
            out[k] = v
    return out


_OPS = {t.__name__: weave.op(t, postprocess_inputs=trace_inputs) for t in TOOLS_L1 + TOOLS_L2 + TOOLS_L3}

_K = {"type": "integer", "description": "how many items to return (1-10)"}
_N = {"type": "integer", "description": "how many earlier wafers of the same run to compare with (3-20)"}
_DESCRIPTIONS = {
    "detection_summary": ("L1. Front-end PCA result for this wafer: score (ratio to the control limit, "
                          "> 1 is an alarm), T2 and SPE with their limits.", {}),
    "top_deviations": ("L1. Sensors ranked by how far this wafer is from the calibration wafers "
                       "(largest abs z per sensor and the feature it came from).", {"k": _K}),
    "other_detectors": ("L1. Scores of two ML detectors (kNN, ECOD) as ratios to their own limits; "
                        "> 1 means that detector alarms too.", {}),
    "recent_context": ("L2. Compare with the earlier wafers of the same run (no labels): share of them "
                       "that alarmed, cosine between this wafer's deviation and theirs (near 1 = moving "
                       "together), and how isolated this wafer is from them.", {"n": _N}),
    "rescore_recent": ("L2. Front-end score again with the centre moved to the median of the earlier "
                       "wafers of the same run. Dropping near or below 1 means the recent wafers moved "
                       "the same way (run-condition change).", {"n": _N}),
    "sensor_contributions": ("L3. Each sensor's share of the SPE and T2 statistics.", {"k": _K}),
    "loop_match": ("L3. Top deviating sensors matched against the compensation-loop signatures "
                   "(pressure-flow, TCP, RF, He) from the etch knowledge document.", {"k": _K}),
    "knowledge_lookup": ("L3. Read the etch knowledge document: sections whose heading contains the topic "
                         "(e.g. 'TCP', 'RF', 'He', '압력', '회차', '센서').",
                         {"topic": {"type": "string", "description": "word to find in section headings"}}),
}
TOOL_SPECS: list[dict] = [
    {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": ["topic"] if name == "knowledge_lookup" else []}}}
    for name, (desc, props) in _DESCRIPTIONS.items()
]
_CLIP = {"n": (3, 20), "k": (1, 10)}


def call_tool(ctx: RunContext, wafer: str, name: str, args: dict) -> dict:
    """Run tool `name` for the bound wafer. Errors come back as {"error": ...}, never raised."""
    if name not in _OPS:
        return {"error": f"unknown tool {name}"}
    args = {k: v for k, v in (args or {}).items() if k != "wafer"}
    try:
        for key, (lo, hi) in _CLIP.items():
            if key in args:
                args[key] = min(max(int(args[key]), lo), hi)
        if name == "knowledge_lookup":
            return _OPS[name](str(args.pop("topic", "")), **args)
        return _OPS[name](ctx, wafer, **args)
    except Exception as e:  # the LLM chose the arguments; report, don't crash
        return {"error": f"{type(e).__name__}: {e}"}
