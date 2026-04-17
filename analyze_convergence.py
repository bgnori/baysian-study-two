from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.continuous_blackbox.analysis import credible_interval_trajectory, posterior_trajectory
from src.continuous_blackbox.simulator import BetaBlackBox


def main() -> None:
    box = BetaBlackBox(alpha=3.0, beta=5.0)
    obs = box.sample(n=400, seed=12)

    traj = posterior_trajectory(obs)
    ci = credible_interval_trajectory(obs, seed=123)

    steps = np.arange(1, len(obs) + 1)
    true_mean = 3.0 / (3.0 + 5.0)

    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)

    axes[0].plot(steps, traj["mean"], label="Estimated mean")
    axes[0].axhline(true_mean, color="black", linestyle="--", label="True mean")
    axes[0].set_ylabel("Mean")
    axes[0].legend()

    axes[1].plot(steps, ci["width"], color="tab:red", label="95% interval width")
    axes[1].set_ylabel("Width")
    axes[1].set_xlabel("Number of observations")
    axes[1].legend()

    fig.suptitle("Convergence of Continuous Black-Box Estimation")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
