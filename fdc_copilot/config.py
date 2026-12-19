"""Project settings from configs/settings.yaml, falling back to the example file."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_settings(path: str | Path | None = None) -> dict:
    if path is None:
        local = ROOT / "configs" / "settings.yaml"
        path = local if local.exists() else ROOT / "configs" / "settings.example.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_env(path: str | Path | None = None) -> None:
    """Read KEY=VALUE lines from .env into os.environ without overriding what the shell already set.

    Values are never printed or logged. Empty values are skipped.
    """
    import os

    path = Path(path) if path else ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value
