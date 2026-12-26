"""OES and RFM files of the same LAM 9600 data set (Eigenvector OES_DATA.mat, RFM_DATA.mat).

Both cover 126 of the 129 wafers. Wafers are matched to the engineering-variable file by the
four digits after the file prefix (l2901 <-> s2901.int <-> r2901.txt); fault labels agree in all
three files. OES has no time axis (about 38 rows per wafer); RFM is sampled every 3.13 s over the
same main-etch window (about 28 rows).
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy.io as sio

from fdc_copilot.data.lam import Wafer

N_OES = 129  # 43 peaks x 3 viewing positions
N_RFM = 70   # sensors S1-S4 and S34: voltage, current, phase at harmonics 1-5


def _key(raw_name: str) -> str:
    return str(raw_name).strip()[1:5]


def _load(path: str | Path, struct: str, drop_first_col: bool) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(str(path))
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)[struct]
    names = list(d.calib_names) + list(d.test_names)
    traces = list(d.calibration) + list(d.test)
    out = {}
    for n, t in zip(names, traces):
        t = np.asarray(t, dtype=float)
        out[_key(n)] = t[:, 1:] if drop_first_col else t
    return out


def load_oes(path: str | Path) -> dict[str, np.ndarray]:
    return _load(path, "OESDATA", drop_first_col=False)


def load_rfm(path: str | Path) -> dict[str, np.ndarray]:
    return _load(path, "RFMDATA", drop_first_col=True)  # first column is TIME


def attach(ws: list[Wafer], oes: dict[str, np.ndarray] | None = None,
           rfm: dict[str, np.ndarray] | None = None) -> list[Wafer]:
    """Wafers present in every given file, with their OES / RFM traces attached. Order is kept."""
    out = []
    for w in ws:
        k = w.name[1:5]
        if (oes is not None and k not in oes) or (rfm is not None and k not in rfm):
            continue
        out.append(replace(w, oes=oes[k] if oes is not None else None, rfm=rfm[k] if rfm is not None else None))
    return out
