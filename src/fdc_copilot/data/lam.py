"""Loader for the LAM 9600 metal etch engineering-variable file (Eigenvector, MACHINE_Data.mat)."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io as sio

VARIABLES: tuple[str, ...] = (
    "Time", "Step Number", "BCl3 Flow", "Cl2 Flow", "RF Btm Pwr", "RF Btm Rfl Pwr", "Endpt A",
    "He Press", "Pressure", "RF Tuner", "RF Load", "RF Phase Err", "RF Pwr", "RF Impedance",
    "TCP Tuner", "TCP Phase Err", "TCP Impedance", "TCP Top Pwr", "TCP Rfl Pwr", "TCP Load",
    "Vat Valve",
)
SENSORS: tuple[str, ...] = tuple(v for v in VARIABLES if v not in ("Time", "Step Number"))

# Fault family (first word of the fault name) -> the variable whose setpoint was changed.
FAMILY_VARIABLE: dict[str, str] = {
    "TCP": "TCP Top Pwr",
    "RF": "RF Btm Pwr",
    "Pr": "Pressure",
    "Cl2": "Cl2 Flow",
    "BCl3": "BCl3 Flow",
    "He": "He Press",
}


@dataclass(frozen=True)
class Wafer:
    name: str
    experiment: str
    order: int
    fault: str | None
    trace: np.ndarray
    oes: np.ndarray | None = None  # OES rows x 129 peak areas (no time axis), see data.spectra
    rfm: np.ndarray | None = None  # RFM rows x 70 channels (TIME column dropped)

    @property
    def family(self) -> str | None:
        return self.fault.split()[0] if self.fault else None


def _wafer(raw_name: str, trace, fault: str | None) -> Wafer:
    name = str(raw_name).strip().removesuffix(".txm")
    return Wafer(name, name[1:3], int(name[3:5]), fault, np.asarray(trace, dtype=float))


def load_lam(path: str | Path, exclude: Iterable[str] = ("l3125",)) -> list[Wafer]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["LAMDATA"]
    names = tuple(str(v).strip() for v in d.variables)
    if names != VARIABLES:
        raise ValueError(f"unexpected variables in {path}: {names}")
    ws = [_wafer(n, t, None) for n, t in zip(d.calib_names, d.calibration)]
    ws += [
        _wafer(n, t, " ".join(str(f).split()))
        for n, t, f in zip(d.test_names, d.test, d.fault_names)
    ]
    skip = set(exclude)
    return sorted((w for w in ws if w.name not in skip), key=lambda w: (w.experiment, w.order))
