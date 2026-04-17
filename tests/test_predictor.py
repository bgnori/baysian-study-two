from __future__ import annotations

from src.continuous_blackbox.predictor import BetaBlackBoxPredictor
from src.continuous_blackbox.simulator import BetaBlackBox


def test_predictor_estimates_reasonable_mean() -> None:
    true_alpha, true_beta = 3.0, 7.0
    box = BetaBlackBox(alpha=true_alpha, beta=true_beta)
    obs = box.sample(n=600, seed=4)

    predictor = BetaBlackBoxPredictor(prior_mean=0.5, prior_strength=6.0)
    predictor.update_many(obs)

    est_mean = predictor.predictive_mean()
    true_mean = true_alpha / (true_alpha + true_beta)
    assert abs(est_mean - true_mean) < 0.05


def test_predictive_interval_is_ordered() -> None:
    box = BetaBlackBox(alpha=2.0, beta=8.0)
    obs = box.sample(n=120, seed=5)

    predictor = BetaBlackBoxPredictor()
    predictor.update_many(obs)
    lo, hi = predictor.predictive_interval(level=0.95, n_samples=5000, seed=6)

    assert 0.0 <= lo < hi <= 1.0
