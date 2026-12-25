"""wandb experiment records: run card (declared vs measured) and run logging."""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import wandb

from fdc_copilot.data.split import FoldData

EXCLUDED_WAFERS = ["l3125"]


def _sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def data_version(path) -> str:
    return "lam-" + _sha256(path)[:8]


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_run_card(config: dict, folds: list[FoldData], data_path) -> dict:
    return {
        "declared": config,
        "measured": {
            "folds": {
                fd.fold.name: {
                    "n_reference": len(fd.reference),
                    "n_calib": len(fd.calib),
                    "n_eval_normal": int((~fd.is_fault).sum()),
                    "n_eval_fault": int(fd.is_fault.sum()),
                }
                for fd in folds
            },
            "excluded_wafers": EXCLUDED_WAFERS,
            "data_sha256": _sha256(data_path),
            "git_commit": _git_commit(),
        },
    }


def log_run(
    name: str,
    group: str,
    config: dict,
    metrics: dict,
    run_card: dict,
    hypothesis: str | None = None,
    tags: tuple[str, ...] = (),
) -> None:
    run = wandb.init(
        project=os.getenv("WANDB_PROJECT", "fdc-copilot"),
        group=group,
        name=name,
        config=config,
        tags=[*tags, *([f"hypothesis={hypothesis}"] if hypothesis else [])],
    )
    run.log(metrics)  # one history point, so workspace panels show each run's value
    run.summary.update(metrics)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "run_card.json"
        path.write_text(json.dumps(run_card, indent=2, ensure_ascii=False), encoding="utf-8")
        art = wandb.Artifact("run-card", type="run-card")
        art.add_file(str(path))
        run.log_artifact(art)
    run.finish()
