import re
from pathlib import Path

DOC = Path(__file__).resolve().parents[1] / "docs" / "domain" / "etch_knowledge.md"


def test_agent_knowledge_names_no_wafers():
    # The agent reads this doc; naming wafers would hand it labels of faults it is scored on.
    assert re.findall(r"\bl\d{4}\b", DOC.read_text(encoding="utf-8")) == []
