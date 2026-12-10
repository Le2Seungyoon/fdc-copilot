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
