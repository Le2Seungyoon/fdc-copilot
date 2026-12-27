"""Every detector candidate by name: the statistical ladder, the PyOD scan and the variants of H08-H16."""

from collections.abc import Callable

from pyod.models.knn import KNN
from pyod.models.kpca import KPCA
from pyod.models.lof import LOF
from pyod.models.ocsvm import OCSVM

from fdc_copilot.data.features import FEATURE_NAMES
from fdc_copilot.detect.base import Detector
from fdc_copilot.detect.combine import AdaptiveWindow, Blockwise, MaxOf, SoftVote
from fdc_copilot.detect.pyod_scan import PCAMCD, PYOD_CANDIDATES, PyODDetector
from fdc_copilot.detect.statistical import PCAAdaptive, PCARecenter, PCAStatic, SensorRule, UnivariateZ

N_FEATURES = len(FEATURE_NAMES)

DETECTORS: dict[str, Callable[[], Detector]] = {
    "univariate-zscore": UnivariateZ,
    "pca-static": PCAStatic,
    "pca-recenter": PCARecenter,
    "pca-adaptive": PCAAdaptive,
    **PYOD_CANDIDATES,
}

# H08: per-feature scale floor (fraction of the feature's reference mean)
SCALE_FLOORS = {"0.1": 0.001, "0.3": 0.003, "1": 0.01}
for tag, fl in SCALE_FLOORS.items():
    DETECTORS |= {
        f"pca-recenter@floor{tag}": lambda fl=fl: PCARecenter(rel_floor=fl),
        f"pca-adaptive@floor{tag}": lambda fl=fl: PCAAdaptive(rel_floor=fl),
        f"pca-mcd@floor{tag}": lambda fl=fl, tag=tag: PyODDetector(f"pca-mcd@floor{tag}", PCAMCD, rel_floor=fl),
        f"knn@floor{tag}": lambda fl=fl, tag=tag: PyODDetector(f"knn@floor{tag}", KNN, rel_floor=fl),
        f"lof@floor{tag}": lambda fl=fl, tag=tag: PyODDetector(f"lof@floor{tag}", LOF, rel_floor=fl),
    }

# H09: OR with the largest single-feature |z|
for base in ("pca-recenter", "pca-adaptive", "pca-mcd"):
    DETECTORS[f"{base}|maxz"] = lambda base=base: MaxOf(f"{base}|maxz", DETECTORS[base], UnivariateZ)

# H10: moving window around PCA+MCD
DETECTORS["pca-mcd-adaptive"] = lambda: AdaptiveWindow("pca-mcd-adaptive", PYOD_CANDIDATES["pca-mcd"])

# H11: wider RBF kernels (gamma below the default 1 / n_features)
for tag, g in {"0.1": 0.1, "0.01": 0.01}.items():
    DETECTORS[f"ocsvm@gamma{tag}"] = lambda g=g, tag=tag: PyODDetector(
        f"ocsvm@gamma{tag}", lambda: OCSVM(gamma=g / N_FEATURES))
    DETECTORS[f"kpca@gamma{tag}"] = lambda g=g, tag=tag: PyODDetector(
        f"kpca@gamma{tag}", lambda: KPCA(gamma=g / N_FEATURES, random_state=0))

# H12: soft voting (equal-weight geometric mean of ratio-to-limit scores)
DETECTORS["soft-mcd+mcdfloor0.3"] = lambda: SoftVote(
    "soft-mcd+mcdfloor0.3", [DETECTORS["pca-mcd"], DETECTORS["pca-mcd@floor0.3"]])
DETECTORS["soft-adaptive+mcd"] = lambda: SoftVote(
    "soft-adaptive+mcd", [DETECTORS["pca-adaptive"], DETECTORS["pca-mcd"]])

# H13: RF Load domain rule (c = 1.5) OR the scalable soft vote
DETECTORS["rule-rfload"] = lambda: SensorRule("rule-rfload", ("RF Load",), c=1.5)
DETECTORS["soft-mcd+mcdfloor0.3|rfload"] = lambda: MaxOf(
    "soft-mcd+mcdfloor0.3|rfload", DETECTORS["soft-mcd+mcdfloor0.3"], DETECTORS["rule-rfload"])

# H16: one detector per sensor block (EV / OES / RFM), combined by geometric mean or max
for base in ("soft-adaptive+mcd", "soft-mcd+mcdfloor0.3"):
    for comb in ("gmean", "max"):
        DETECTORS[f"block-{comb}:{base}"] = lambda base=base, comb=comb: Blockwise(
            f"block-{comb}:{base}", DETECTORS[base], combine=comb)

_PYOD_BASES = ("pca-mcd", "knn", "lof", "ocsvm", "kpca")


def family(name: str) -> str:
    """'ensemble' for soft votes, 'pyod' for PyOD-based candidates (and variants), else 'statistical'."""
    if name.startswith(("soft-", "block-")):
        return "ensemble"
    if name.startswith("rule-"):
        return "rule"
    return "pyod" if name in PYOD_CANDIDATES or name.startswith(_PYOD_BASES) else "statistical"
