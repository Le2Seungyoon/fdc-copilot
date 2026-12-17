import importlib.util


def test_subpackages_import():
    import fdc_copilot.analysis  # noqa: F401
    import fdc_copilot.data  # noqa: F401
    import fdc_copilot.detect  # noqa: F401
    import fdc_copilot.verify  # noqa: F401
    import fdc_copilot.agent  # noqa: F401


def test_old_modules_removed():
    # agent/ was a legacy module name; it is now the verifier C package.
    for old in ("api", "dashboard", "streaming", "data_pipeline"):
        assert importlib.util.find_spec(f"fdc_copilot.{old}") is None
