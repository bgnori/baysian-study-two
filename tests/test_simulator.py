from __future__ import annotations

import numpy as np

from src.continuous_blackbox.simulator import BetaBlackBox, TimeVaryingBetaBlackBox


def test_beta_blackbox_samples_in_unit_interval() -> None:
    box = BetaBlackBox(alpha=2.0, beta=5.0)
    xs = box.sample(n=500, seed=1)
    assert np.all(xs >= 0.0)
    assert np.all(xs <= 1.0)


def test_time_varying_blackbox_changes_segment_mean() -> None:
    box = TimeVaryingBetaBlackBox.from_iterable(
        [(100, 2.0, 9.0), (200, 9.0, 2.0)]
    )
    xs = box.sample(n=200, seed=2)

    first_half = xs[:100].mean()
    second_half = xs[100:].mean()
    assert second_half > first_half
