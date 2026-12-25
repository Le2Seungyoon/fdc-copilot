"""Classical PCA T2 / SPE on the three folds (H04 add-on).

Crosses the statistic (T2 only, SPE only, either), the control limit (analytic: F distribution
for T2 and Jackson-Mudholkar for SPE; or leave-one-out empirical, as PCAMonitor uses), the
centring (static reference, or recentred on the calibration wafers) and the reference
preprocessing (pooled, run-centered). Prints totals over the folds; nothing is logged.

Usage:
  python scripts/classical_t2_spe.py
"""

import numpy as np
from scipy import stats

from fdc_copilot.config import ROOT, load_settings
from fdc_copilot.data.lam import load_lam
from fdc_copilot.data.split import fold_data, folds
from fdc_copilot.detect.pca import PCAMonitor

Q = 0.99
ws = load_lam(ROOT / load_settings()["lam_etch"]["machine_file"])


def analytic_limits(m: PCAMonitor, X: np.ndarray) -> tuple[float, float]:
    n, k = len(X), m.k_
    t2 = k * (n - 1) * (n + 1) / (n * (n - k)) * stats.f.ppf(Q, k, n - k)
    z = (X - X.mean(0)) / m.scale_
    lam = np.linalg.svd(z, compute_uv=False) ** 2 / (n - 1)
    r = lam[k:]
    th1, th2, th3 = r.sum(), (r**2).sum(), (r**3).sum()
    h0 = 1 - 2 * th1 * th3 / (3 * th2**2)
    ca = stats.norm.ppf(Q)
    spe = th1 * (ca * np.sqrt(2 * th2 * h0**2) / th1 + 1 + th2 * h0 * (h0 - 1) / th1**2) ** (1 / h0)
    return float(t2), float(spe)


res = {}
for pp in ("pooled", "run-centered"):
    for f in folds():
        fd = fold_data(ws, f, preprocess=pp)
        y = fd.is_fault
        m = PCAMonitor().fit(fd.reference)  # LOO limits
        lims = {"LOO": (m.t2_limit_, m.spe_limit_), "analytic": analytic_limits(m, fd.reference)}
        for centre in ("static", "recenter"):
            if centre == "recenter":
                m.recenter(fd.calib.mean(0))
            t2, spe = m.stats(fd.X_eval)
            for lname, (lt, ls) in lims.items():
                for stat, s in {"T2": t2 / lt, "SPE": spe / ls, "T2|SPE": np.maximum(t2 / lt, spe / ls)}.items():
                    key = (pp, centre, lname, stat)
                    a = res.setdefault(key, {"miss": 0, "fa": 0, "nn": 0, "esc": 0, "n": 0, "single": False})
                    al = s > 1
                    a["miss"] += int((~al & y).sum())
                    a["fa"] += int((al & ~y).sum())
                    a["nn"] += int((~y).sum())
                    a["esc"] += int(((s > 1) & (s < 6)).sum())
                    a["n"] += len(y)
                    a["single"] |= bool(al.all() or (~al).all())
            if centre == "recenter":
                m.mean_ = fd.reference.mean(0)
        print(f.name, pp, "k =", m.k_, "limits LOO", np.round(lims["LOO"], 1), "analytic", np.round(lims["analytic"], 1))

print("\npreprocess | centring | limit | statistic | missed (/21) | FA (/92) | agent calls | single")
for (pp, c, ln, st), a in res.items():
    print(f"{pp:12} | {c:8} | {ln:8} | {st:6} | {a['miss']:2} | {a['fa']:2} ({a['fa']/a['nn']:.0%}) "
          f"| {a['esc']/a['n']:.0%} | {'yes' if a['single'] else ''}")
