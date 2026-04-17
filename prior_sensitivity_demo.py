from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.continuous_blackbox.predictor import BetaBlackBoxPredictor
from src.continuous_blackbox.simulator import BetaBlackBox


def fit_mean(observations: np.ndarray, prior_strength: float) -> float:
    predictor = BetaBlackBoxPredictor(prior_mean=0.5, prior_strength=prior_strength)
    predictor.update_many(observations)
    return predictor.predictive_mean()


def main() -> None:
    box = BetaBlackBox(alpha=4.0, beta=3.0)
    observations = box.sample(n=40, seed=21)

    strengths = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0])
    estimates = np.array([fit_mean(observations, s) for s in strengths])
    true_mean = 4.0 / 7.0

    plt.figure(figsize=(8, 4.5))
    plt.plot(strengths, estimates, marker="o", label="Estimated mean")
    plt.axhline(true_mean, linestyle="--", color="black", label="True mean")
    plt.xscale("log", base=2)
    plt.xlabel("Prior strength (log2 scale)")
    plt.ylabel("Predictive mean")
    plt.title("Prior Sensitivity on Continuous Black-Box Mean")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
