from pathlib import Path

import pytest

from fdc_copilot.config import load_settings
from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import folds
from fdc_copilot.verify.context import build_context

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def lam_path() -> Path:
    path = ROOT / load_settings()["lam_etch"]["machine_file"]
    if not path.exists():
        pytest.skip(f"LAM data not found: {path}")
    return path


@pytest.fixture(scope="session")
def ws(lam_path):
    return load_lam(lam_path)


# The fold targeting run 31: its candidates hold both false alarms (11) and faults (6).
@pytest.fixture(scope="session")
def ctx(ws):
    return build_context(ws, folds()[1])


@pytest.fixture
def fresh_ctx(ws):
    return build_context(ws, folds()[1])


@pytest.fixture(scope="session")
def all_ctxs(ws):
    """Every fold the verifier runs on."""
    return [build_context(ws, f) for f in folds()]
