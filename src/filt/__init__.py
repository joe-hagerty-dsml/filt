"""filt - state-space, tail-risk, and scoring primitives for energy modeling."""

from filt import backend
from filt.backend import Backend, available_backends, set_backend, use_backend
from filt.contracts import ScenarioSet
from filt.kalman import KalmanFilter
from filt.parallel import default_workers, map_solves
from filt.scoring import coverage, crps_ensemble, pinball_loss

__version__ = "0.2.0"
__all__ = [
    "ScenarioSet",
    "KalmanFilter",
    "pinball_loss",
    "crps_ensemble",
    "coverage",
    "backend",
    "Backend",
    "set_backend",
    "use_backend",
    "available_backends",
    "map_solves",
    "default_workers",
]
