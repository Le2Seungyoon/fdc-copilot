"""Every detector candidate by name: the statistical ladder plus the PyOD scan."""

from collections.abc import Callable

from fdc_copilot.detect.base import Detector
from fdc_copilot.detect.pyod_scan import PYOD_CANDIDATES
from fdc_copilot.detect.statistical import PCAAdaptive, PCARecenter, PCAStatic, UnivariateZ

DETECTORS: dict[str, Callable[[], Detector]] = {
    "univariate-zscore": UnivariateZ,
    "pca-static": PCAStatic,
    "pca-recenter": PCARecenter,
    "pca-adaptive": PCAAdaptive,
    **PYOD_CANDIDATES,
}
