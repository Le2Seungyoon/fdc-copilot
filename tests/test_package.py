import importlib.util


def test_subpackages_import():
    import fdc_copilot.analysis  # noqa: F401
    import fdc_copilot.data  # noqa: F401
    import fdc_copilot.detect  # noqa: F401


def test_old_modules_removed():
    for old in ("agent", "api", "dashboard", "streaming", "data_pipeline"):
        assert importlib.util.find_spec(f"fdc_copilot.{old}") is None
