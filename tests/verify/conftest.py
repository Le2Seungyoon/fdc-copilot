import pytest

from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import dev_folds
from fdc_copilot.verify.context import build_context


@pytest.fixture(scope="session")
def ws(lam_path):
    return load_lam(lam_path)


@pytest.fixture(scope="session")
def ctx(ws):
    return build_context(ws, dev_folds()[0])


@pytest.fixture
def fresh_ctx(ws):
    return build_context(ws, dev_folds()[0])
