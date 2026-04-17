"""Continuous [0, 1] black-box estimation utilities."""

from .predictor import BetaBlackBoxPredictor
from .simulator import BetaBlackBox, TimeVaryingBetaBlackBox
from .analysis import (
    posterior_trajectory,
    credible_interval_trajectory,
    entropy_trajectory,
    metropolis_hastings_beta_posterior,
)

__all__ = [
    "BetaBlackBoxPredictor",
    "BetaBlackBox",
    "TimeVaryingBetaBlackBox",
    "posterior_trajectory",
    "credible_interval_trajectory",
    "entropy_trajectory",
    "metropolis_hastings_beta_posterior",
]
