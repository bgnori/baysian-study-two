from __future__ import annotations

import numpy as np

from src.continuous_blackbox.analysis import (
    credible_interval_trajectory,
    metropolis_hastings_beta_posterior,
    posterior_trajectory,
)
from src.continuous_blackbox.simulator import BetaBlackBox


def test_posterior_trajectory_length_matches_observations() -> None:
    obs = BetaBlackBox(alpha=4.0, beta=3.0).sample(n=80, seed=9)
    result = posterior_trajectory(obs)
    assert len(result["alpha"]) == 80
    assert len(result["beta"]) == 80
    assert len(result["mean"]) == 80


def test_credible_interval_width_tends_to_shrink() -> None:
    obs = BetaBlackBox(alpha=2.5, beta=6.0).sample(n=250, seed=10)
    result = credible_interval_trajectory(obs, n_draws=3000, seed=11)

    early = float(np.mean(result["width"][:40]))
    late = float(np.mean(result["width"][-40:]))
    assert late < early


def test_mcmc_returns_positive_parameters() -> None:
    obs = BetaBlackBox(alpha=3.5, beta=2.5).sample(n=140, seed=12)
    result = metropolis_hastings_beta_posterior(
        obs,
        n_samples=1000,
        burn_in=300,
        step_scale=0.1,
        seed=13,
    )

    assert np.all(result["alpha"] > 0)
    assert np.all(result["beta"] > 0)
    assert 0.0 < result["acceptance_rate"] < 1.0
