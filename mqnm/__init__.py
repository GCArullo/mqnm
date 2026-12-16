"""mqnm: which quasinormal modes a black-hole ringdown measures, per detector."""

from .detection import CRITERIA, Criterion
from .detectors import network
from .forecast import Forecast, Settings, forecast, rho_220
from .prior import PRESETS, Prior
from .source import Binary
from .spectrum import Label, mode_set

__all__ = ["CRITERIA", "Criterion", "network", "Forecast", "Settings", "forecast", "rho_220", "PRESETS", "Prior",
           "Binary", "Label", "mode_set"]
__version__ = "1.0.1"

from ._threads import limit_blas_threads as _limit_blas_threads

_limit_blas_threads()  # BLAS threads <= the CPUs this process may use (mqnm/_threads.py)
