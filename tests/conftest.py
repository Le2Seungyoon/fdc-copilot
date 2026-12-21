from pathlib import Path

import pytest

from fdc_copilot.config import load_settings
from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import dev_folds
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


@pytest.fixture(scope="session")
def ctx(ws):
    return build_context(ws, dev_folds()[0])


@pytest.fixture
def fresh_ctx(ws):
    return build_context(ws, dev_folds()[0])


@pytest.fixture(scope="session")
def all_ctxs(ws):
    """Every fold the verifier runs on: the dev folds and the test fold."""
    from fdc_copilot.data.split import test_fold

    return [build_context(ws, f) for f in [*dev_folds(), test_fold()]]
