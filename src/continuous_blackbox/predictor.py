from __future__ import annotations

from dataclasses import dataclass, field
from math import lgamma, log

import numpy as np


def _clip_unit_interval(values: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return np.clip(values, eps, 1.0 - eps)


def beta_log_pdf(x: np.ndarray | float, alpha: float, beta: float) -> np.ndarray:
    x_array = np.asarray(x, dtype=float)
    x_array = _clip_unit_interval(x_array)
    norm = lgamma(alpha + beta) - lgamma(alpha) - lgamma(beta)
    return norm + (alpha - 1.0) * np.log(x_array) + (beta - 1.0) * np.log(1.0 - x_array)


@dataclass
class BetaBlackBoxPredictor:
    """Online estimator for a Beta-distributed black-box over [0, 1]."""

    prior_mean: float = 0.5
    prior_strength: float = 4.0
    prior_variance: float = 0.02
    min_concentration: float = 2.0

    _sum_x: float = field(default=0.0, init=False)
    _sum_x2: float = field(default=0.0, init=False)
    _n: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.prior_mean < 1.0:
            raise ValueError("prior_mean must be in (0, 1)")
        if self.prior_strength <= 0:
            raise ValueError("prior_strength must be positive")
        if self.prior_variance <= 0:
            raise ValueError("prior_variance must be positive")
        if self.min_concentration <= 0:
            raise ValueError("min_concentration must be positive")

    @property
    def n_observations(self) -> int:
        return self._n

    def update(self, x: float) -> None:
        if x < 0.0 or x > 1.0:
            raise ValueError("observation must be in [0, 1]")
        self._sum_x += float(x)
        self._sum_x2 += float(x) * float(x)
        self._n += 1

    def update_many(self, values: np.ndarray | list[float]) -> None:
        arr = np.asarray(values, dtype=float)
        if arr.ndim != 1:
            raise ValueError("values must be one-dimensional")
        if np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError("all observations must be in [0, 1]")
        self._sum_x += float(arr.sum())
        self._sum_x2 += float(np.square(arr).sum())
        self._n += int(arr.size)

    def sample_mean(self) -> float:
        if self._n == 0:
            return self.prior_mean
        return self._sum_x / self._n

    def sample_variance(self) -> float:
        if self._n < 2:
            return self.prior_variance
        mean = self.sample_mean()
        raw = (self._sum_x2 / self._n) - mean * mean
        return max(raw, 1e-8)

    def estimated_params(self) -> tuple[float, float]:
        n = float(self._n)
        weighted_mean = (
            (self.prior_strength * self.prior_mean + self._sum_x)
            / (self.prior_strength + max(n, 1e-12))
        )

        sample_var = self.sample_variance()
        weighted_var = (
            self.prior_strength * self.prior_variance + n * sample_var
        ) / (self.prior_strength + max(n, 1e-12))

        max_var = weighted_mean * (1.0 - weighted_mean) - 1e-9
        clipped_var = min(max(weighted_var, 1e-8), max(max_var, 1e-8))
        concentration = weighted_mean * (1.0 - weighted_mean) / clipped_var - 1.0
        concentration = max(concentration, self.min_concentration)

        alpha = weighted_mean * concentration
        beta = (1.0 - weighted_mean) * concentration
        return float(alpha), float(beta)

    def predictive_mean(self) -> float:
        alpha, beta = self.estimated_params()
        return alpha / (alpha + beta)

    def predictive_variance(self) -> float:
        alpha, beta = self.estimated_params()
        total = alpha + beta
        return alpha * beta / (total * total * (total + 1.0))

    def predictive_interval(
        self,
        level: float = 0.95,
        n_samples: int = 20000,
        seed: int | None = None,
    ) -> tuple[float, float]:
        if not 0.0 < level < 1.0:
            raise ValueError("level must be in (0, 1)")
        if n_samples <= 100:
            raise ValueError("n_samples must be greater than 100")
        alpha, beta = self.estimated_params()
        rng = np.random.default_rng(seed)
        draws = rng.beta(alpha, beta, size=n_samples)
        tail = (1.0 - level) / 2.0
        lo, hi = np.quantile(draws, [tail, 1.0 - tail])
        return float(lo), float(hi)

    def mean_posterior_params(self) -> tuple[float, float]:
        """Pseudo-posterior for the latent mean using fractional counts."""
        alpha0 = self.prior_mean * self.prior_strength
        beta0 = (1.0 - self.prior_mean) * self.prior_strength
        return alpha0 + self._sum_x, beta0 + self._n - self._sum_x

    def mean_interval(
        self,
        level: float = 0.95,
        n_samples: int = 20000,
        seed: int | None = None,
    ) -> tuple[float, float]:
        if not 0.0 < level < 1.0:
            raise ValueError("level must be in (0, 1)")
        if n_samples <= 100:
            raise ValueError("n_samples must be greater than 100")

        alpha_mu, beta_mu = self.mean_posterior_params()
        rng = np.random.default_rng(seed)
        draws = rng.beta(alpha_mu, beta_mu, size=n_samples)
        tail = (1.0 - level) / 2.0
        lo, hi = np.quantile(draws, [tail, 1.0 - tail])
        return float(lo), float(hi)

    def differential_entropy(self, n_points: int = 4096) -> float:
        alpha, beta = self.estimated_params()
        grid = np.linspace(1e-6, 1.0 - 1e-6, n_points)
        log_pdf = beta_log_pdf(grid, alpha, beta)
        pdf = np.exp(log_pdf)
        entropy = -np.trapz(pdf * log_pdf, grid)
        return float(entropy)

    def log_likelihood(self, observations: np.ndarray | list[float]) -> float:
        arr = np.asarray(observations, dtype=float)
        if np.any((arr <= 0.0) | (arr >= 1.0)):
            arr = _clip_unit_interval(arr)
        alpha, beta = self.estimated_params()
        return float(beta_log_pdf(arr, alpha, beta).sum())
