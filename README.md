# FDC on etch sensor traces

Fault detection on a plasma etch tool's sensor traces: statistical, ML and DL detectors, plus a layered judgement (data → context → interpretation) that widens its evidence only when a case is uncertain and returns True / False / Uncertain with the reasons.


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
fdc_copilot/  package (module layout to be reorganised around the plan's layers)
tests/
```

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra data --extra dev
cp configs/settings.example.yaml configs/settings.yaml
```
