from __future__ import annotations

from math import lgamma, log

import numpy as np

from .predictor import BetaBlackBoxPredictor


def posterior_trajectory(
    observations: np.ndarray | list[float],
    predictor: BetaBlackBoxPredictor | None = None,
) -> dict[str, np.ndarray]:
    arr = np.asarray(observations, dtype=float)
    model = predictor or BetaBlackBoxPredictor()

    alphas = np.empty(arr.size)
    betas = np.empty(arr.size)
    means = np.empty(arr.size)

    for i, x in enumerate(arr):
        model.update(float(x))
        a, b = model.estimated_params()
        alphas[i] = a
        betas[i] = b
        means[i] = a / (a + b)

    return {"alpha": alphas, "beta": betas, "mean": means}


def credible_interval_trajectory(
    observations: np.ndarray | list[float],
    level: float = 0.95,
    n_draws: int = 8000,
    seed: int | None = None,
    predictor: BetaBlackBoxPredictor | None = None,
) -> dict[str, np.ndarray]:
    arr = np.asarray(observations, dtype=float)
    model = predictor or BetaBlackBoxPredictor()
    lower = np.empty(arr.size)
    upper = np.empty(arr.size)
    width = np.empty(arr.size)

    rng = np.random.default_rng(seed)

    for i, x in enumerate(arr):
        model.update(float(x))
        lo, hi = model.mean_interval(level=level, n_samples=n_draws, seed=int(rng.integers(1, 10**9)))
        lower[i], upper[i] = lo, hi
        width[i] = hi - lo

    return {"lower": lower, "upper": upper, "width": width}


def entropy_trajectory(
    observations: np.ndarray | list[float],
    predictor: BetaBlackBoxPredictor | None = None,
) -> np.ndarray:
    arr = np.asarray(observations, dtype=float)
    model = predictor or BetaBlackBoxPredictor()
    entropy_values = np.empty(arr.size)

    for i, x in enumerate(arr):
        model.update(float(x))
        entropy_values[i] = model.differential_entropy()

    return entropy_values


def _log_beta_likelihood(observations: np.ndarray, alpha: float, beta: float) -> float:
    obs = np.clip(observations, 1e-9, 1.0 - 1e-9)
    n = obs.size
    log_norm = lgamma(alpha + beta) - lgamma(alpha) - lgamma(beta)
    return (
        n * log_norm
        + (alpha - 1.0) * float(np.log(obs).sum())
        + (beta - 1.0) * float(np.log(1.0 - obs).sum())
    )


def _log_gamma_prior(x: float, shape: float, rate: float) -> float:
    if x <= 0:
        return -np.inf
    return (shape - 1.0) * log(x) - rate * x


def _log_posterior(
    observations: np.ndarray,
    alpha: float,
    beta: float,
    prior_shape: float,
    prior_rate: float,
) -> float:
    return (
        _log_beta_likelihood(observations, alpha, beta)
        + _log_gamma_prior(alpha, prior_shape, prior_rate)
        + _log_gamma_prior(beta, prior_shape, prior_rate)
    )


def metropolis_hastings_beta_posterior(
    observations: np.ndarray | list[float],
    n_samples: int = 4000,
    burn_in: int = 1000,
    step_scale: float = 0.1,
    prior_shape: float = 2.0,
    prior_rate: float = 0.2,
    seed: int | None = None,
) -> dict[str, np.ndarray | float]:
    if n_samples <= 0 or burn_in < 0:
        raise ValueError("n_samples must be > 0 and burn_in must be >= 0")
    if step_scale <= 0:
        raise ValueError("step_scale must be positive")

    obs = np.asarray(observations, dtype=float)
    if obs.ndim != 1 or obs.size == 0:
        raise ValueError("observations must be a non-empty one-dimensional array")

    rng = np.random.default_rng(seed)

    mean = float(obs.mean())
    var = float(obs.var())
    var = min(max(var, 1e-4), mean * (1.0 - mean) - 1e-6)
    concentration = mean * (1.0 - mean) / var - 1.0
    concentration = max(concentration, 2.0)
    alpha = mean * concentration
    beta = (1.0 - mean) * concentration

    total_steps = burn_in + n_samples
    alpha_chain = np.empty(n_samples)
    beta_chain = np.empty(n_samples)
    accepted = 0

    current_lp = _log_posterior(obs, alpha, beta, prior_shape, prior_rate)

    for t in range(total_steps):
        log_alpha_prop = np.log(alpha) + rng.normal(0.0, step_scale)
        log_beta_prop = np.log(beta) + rng.normal(0.0, step_scale)
        alpha_prop = float(np.exp(log_alpha_prop))
        beta_prop = float(np.exp(log_beta_prop))

        prop_lp = _log_posterior(obs, alpha_prop, beta_prop, prior_shape, prior_rate)

        log_q_current_given_prop = -0.5 * (
            ((np.log(alpha) - np.log(alpha_prop)) / step_scale) ** 2
            + ((np.log(beta) - np.log(beta_prop)) / step_scale) ** 2
        )
        log_q_prop_given_current = -0.5 * (
            ((np.log(alpha_prop) - np.log(alpha)) / step_scale) ** 2
            + ((np.log(beta_prop) - np.log(beta)) / step_scale) ** 2
        )

        log_accept = (
            prop_lp
            + log_q_current_given_prop
            - current_lp
            - log_q_prop_given_current
        )

        if log(rng.uniform()) < min(0.0, log_accept):
            alpha = alpha_prop
            beta = beta_prop
            current_lp = prop_lp
            accepted += 1

        if t >= burn_in:
            idx = t - burn_in
            alpha_chain[idx] = alpha
            beta_chain[idx] = beta

    return {
        "alpha": alpha_chain,
        "beta": beta_chain,
        "acceptance_rate": accepted / total_steps,
    }
