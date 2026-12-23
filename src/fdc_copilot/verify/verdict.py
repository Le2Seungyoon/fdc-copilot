"""One verdict format shared by the rule verifier (B) and the agent (C)."""

from dataclasses import asdict, dataclass, field

from fdc_copilot.data.lam import FAMILY_VARIABLE

LABELS: tuple[str, ...] = ("True", "False", "Uncertain")
LAYERS: tuple[str, ...] = ("L1", "L2", "L3")


@dataclass
class Verdict:
    wafer: str
    label: str
    confidence: float
    families: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    layer: str = "L1"

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}, got {self.label!r}")
        if self.layer not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}, got {self.layer!r}")
        bad = [f for f in self.families if f not in FAMILY_VARIABLE]
        if bad:
            raise ValueError(f"unknown families {bad}; use {tuple(FAMILY_VARIABLE)}")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError(f"confidence must be in [0, 1], got {self.confidence}")

    def to_dict(self) -> dict:
        return asdict(self)
