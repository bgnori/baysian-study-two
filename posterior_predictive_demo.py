from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.continuous_blackbox.predictor import BetaBlackBoxPredictor
from src.continuous_blackbox.simulator import BetaBlackBox


def main() -> None:
    box = BetaBlackBox(alpha=2.0, beta=8.0)
    obs = box.sample(n=150, seed=100)

    predictor = BetaBlackBoxPredictor(prior_mean=0.4, prior_strength=6.0)
    predictor.update_many(obs)
    a_hat, b_hat = predictor.estimated_params()

    rng = np.random.default_rng(101)
    posterior_predictive = rng.beta(a_hat, b_hat, size=5000)

    plt.figure(figsize=(8, 4.5))
    plt.hist(obs, bins=25, density=True, alpha=0.45, label="Observed")
    plt.hist(
        posterior_predictive,
        bins=40,
        density=True,
        alpha=0.45,
        label="Posterior predictive",
    )
    plt.xlabel("x")
    plt.ylabel("Density")
    plt.title("Observed vs Posterior Predictive Distribution")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
