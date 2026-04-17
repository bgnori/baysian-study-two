from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class BetaBlackBox:
    """A black-box generator that emits values in [0, 1] from Beta(alpha, beta)."""

    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("alpha and beta must be positive")

    def sample(self, n: int = 1, seed: int | None = None) -> np.ndarray:
        if n <= 0:
            raise ValueError("n must be positive")
        rng = np.random.default_rng(seed)
        return rng.beta(self.alpha, self.beta, size=n)


@dataclass(frozen=True)
class TimeVaryingBetaBlackBox:
    """A piecewise-constant Beta black-box useful for drift experiments."""

    segments: tuple[tuple[int, float, float], ...]

    def __post_init__(self) -> None:
        if not self.segments:
            raise ValueError("segments must not be empty")
        prev_end = 0
        for end_index, alpha, beta in self.segments:
            if end_index <= prev_end:
                raise ValueError("segment end indices must be strictly increasing")
            if alpha <= 0 or beta <= 0:
                raise ValueError("alpha and beta must be positive")
            prev_end = end_index

    @classmethod
    def from_iterable(cls, segments: Iterable[tuple[int, float, float]]) -> "TimeVaryingBetaBlackBox":
        return cls(tuple(segments))

    def sample(self, n: int, seed: int | None = None) -> np.ndarray:
        if n <= 0:
            raise ValueError("n must be positive")

        rng = np.random.default_rng(seed)
        out = np.empty(n)

        start = 0
        for end_index, alpha, beta in self.segments:
            if start >= n:
                break
            seg_end = min(end_index, n)
            size = seg_end - start
            if size > 0:
                out[start:seg_end] = rng.beta(alpha, beta, size=size)
                start = seg_end

        if start < n:
            _, alpha, beta = self.segments[-1]
            out[start:n] = rng.beta(alpha, beta, size=n - start)

        return out
