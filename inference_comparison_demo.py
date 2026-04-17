from __future__ import annotations

import numpy as np

from src.continuous_blackbox.analysis import metropolis_hastings_beta_posterior
from src.continuous_blackbox.predictor import BetaBlackBoxPredictor
from src.continuous_blackbox.simulator import BetaBlackBox


def main() -> None:
    true_alpha, true_beta = 5.0, 3.5
    box = BetaBlackBox(alpha=true_alpha, beta=true_beta)
    obs = box.sample(n=250, seed=11)

    moment_model = BetaBlackBoxPredictor(prior_mean=0.5, prior_strength=5.0)
    moment_model.update_many(obs)
    a_moment, b_moment = moment_model.estimated_params()

    mcmc = metropolis_hastings_beta_posterior(
        obs,
        n_samples=5000,
        burn_in=1200,
        step_scale=0.08,
        seed=22,
    )
    a_mcmc = float(np.mean(mcmc["alpha"]))
    b_mcmc = float(np.mean(mcmc["beta"]))

    print("=== Inference Method Comparison ===")
    print(f"true alpha,beta: ({true_alpha:.2f}, {true_beta:.2f})")
    print(f"moment alpha,beta: ({a_moment:.2f}, {b_moment:.2f})")
    print(f"MCMC mean alpha,beta: ({a_mcmc:.2f}, {b_mcmc:.2f})")
    print(f"MCMC acceptance rate: {mcmc['acceptance_rate']:.3f}")


if __name__ == "__main__":
    main()
