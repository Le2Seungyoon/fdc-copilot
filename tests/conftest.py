from pathlib import Path

import pytest

from fdc_copilot.config import load_settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def lam_path() -> Path:
    path = ROOT / load_settings()["lam_etch"]["machine_file"]
    if not path.exists():
        pytest.skip(f"LAM data not found: {path}")
    return path
