from __future__ import annotations

from src.continuous_blackbox.predictor import BetaBlackBoxPredictor
from src.continuous_blackbox.simulator import BetaBlackBox


def main() -> None:
    box = BetaBlackBox(alpha=2.5, beta=6.0)
    observations = box.sample(n=200, seed=7)

    predictor = BetaBlackBoxPredictor(prior_mean=0.5, prior_strength=8.0)
    predictor.update_many(observations)

    alpha_hat, beta_hat = predictor.estimated_params()
    lo, hi = predictor.predictive_interval(level=0.95, seed=42)

    print("=== Continuous Black-Box Demo ===")
    print(f"true params: alpha=2.5, beta=6.0")
    print(f"estimated params: alpha={alpha_hat:.3f}, beta={beta_hat:.3f}")
    print(f"predictive mean: {predictor.predictive_mean():.4f}")
    print(f"95% predictive interval: [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
