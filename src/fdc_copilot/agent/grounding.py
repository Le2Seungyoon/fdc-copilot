"""Check that numbers cited as evidence actually appear in this wafer's tool outputs."""

import math
import re

_NUM = re.compile(r"(?<![A-Za-z0-9_.])[-+]?\d+(?:\.\d+)?")
_FREE = (0.0, 1.0)


def numbers(text: str) -> list[float]:
    """Numbers in free text, skipping digits glued to names (Cl2, L2, s4)."""
    return [float(m) for m in _NUM.findall(text)]


def _collect(obj, out: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out.extend(numbers(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect(v, out)


def ungrounded(evidence: list[str], outputs: list[dict]) -> list[str]:
    """Number strings in the evidence that match no tool output value (relative tolerance 1e-3)."""
    known: list[float] = []
    _collect(outputs, known)
    bad = []
    for line in evidence:
        for s in _NUM.findall(line):
            x = float(s)
            if x in _FREE or abs(x) in _FREE:
                continue
            if not any(math.isclose(x, k, rel_tol=1e-3, abs_tol=1e-3) for k in known):
                bad.append(s)
    return bad
