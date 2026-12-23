# FDC on etch sensor traces

Statistical fault detection on a plasma etch tool raises many alarm candidates when run conditions shift. An agent then checks each candidate with etch domain knowledge and analysis tools (statistical and ML) and returns True / False / Uncertain with its reasons, to cut false alarms without missing faults.


## Data

LAM 9600 metal etch data set (Eigenvector Research), engineering variables of 129 wafers — 108 normal and 21 with intentionally induced faults — from 3 experiments run weeks apart.

- Source: https://eigenvector.com/resources/data-sets/metal-etch-data-for-fault-detection-evaluation/
- Paper: B.M. Wise, N.B. Gallagher, S.W. Butler, D.D. White, Jr. and G.G. Barna, "A Comparison of Principal Components Analysis, Multi-way Principal Components Analysis, Tri-linear Decomposition and Parallel Factor Analysis for Fault Detection in a Semiconductor Etch Process", *J. Chemometrics* 13, 379–396 (1999).
- Put `MACHINE_Data.mat` in `data/raw/lam_etch/`. The file is not redistributed here.

## Layout

```
configs/        settings.example.yaml -> copy to settings.yaml for local overrides
data/raw/       source files (lam_etch/)
data/interim/   intermediate data
data/processed/ model inputs
docs/           plan and analysis notes
notebooks/      exploration
scripts/        one-off / CLI entry points
src/fdc_copilot/  package: data/ (loading, features)  detect/ (detectors)  analysis/ (challenge, responses)
tests/
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
cp configs/settings.example.yaml configs/settings.yaml
```

### Windows

`uv sync` works on most Windows machines. On some, it stops with `Failed to update Windows PE resources ... uv-trampoline-*.exe` because it cannot write the launcher executables it creates for console scripts (an antivirus or endpoint agent blocking edits to new `.exe` files is the likely cause). In that case, build the environment with the standard `venv` module and install the locked versions with pip (PowerShell, from the repo root):

```powershell
& (uv python find 3.13) -m venv .venv          # any Python 3.11+ works
uv export --extra dev --no-hashes --no-emit-project --frozen -o requirements-lock.txt
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m pip install --no-deps -e .
Remove-Item requirements-lock.txt
Copy-Item configs\settings.example.yaml configs\settings.yaml
```

Then run everything through the environment's Python instead of `uv run`:

```powershell
.venv\Scripts\python -m pytest -m "not live"
.venv\Scripts\python scripts\run_detectors.py --help
```
