"""filt - state-space, tail-risk, and scoring primitives for energy modeling."""

from filt import backend
from filt.backend import Backend, available_backends, set_backend, use_backend
from filt.contracts import ScenarioSet
from filt.evt import gpd_mle, gpd_profile_interval, return_level
from filt.kalman import KalmanFilter
from filt.markov import MarkovSwitching, fit_two_state, simulate_two_state
from filt.parallel import default_workers, map_solves
from filt.scoring import coverage, crps_ensemble, pinball_loss

__version__ = "0.3.0"
__all__ = [
    "ScenarioSet",
    "KalmanFilter",
    "MarkovSwitching",
    "fit_two_state",
    "simulate_two_state",
    "gpd_mle",
    "gpd_profile_interval",
    "return_level",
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
