"""Row-wise predictive uncertainty at fixed shared network weights."""

from dataclasses import dataclass
from statistics import NormalDist

import torch
from torch import Tensor


@dataclass(frozen=True)
class Predictive:
    """Response moments and central intervals, one entry per input row.

    The variance of the conditional mean measures variation across effect draws.
    The expected conditional variance measures the remaining observation noise.
    """

    mean: Tensor
    effect_variance: Tensor
    noise_variance: Tensor
    _draws: Tensor | None = None

    @property
    def variance(self) -> Tensor:
        """Total variance from individual effects and observation noise."""
        return self.effect_variance + self.noise_variance

    @property
    def stddev(self) -> Tensor:
        return self.variance.sqrt()

    def interval(self, level: float = 0.95) -> tuple[Tensor, Tensor]:
        """Return pointwise equal-tailed bounds for a future observation."""
        if not 0 < level < 1:
            raise ValueError("Expected 0 < level < 1")
        tail = (1 - level) / 2
        if self._draws is None:
            width = -NormalDist().inv_cdf(tail) * self.stddev
            return self.mean - width, self.mean + width
        q = self._draws.new_tensor([tail, 1 - tail])
        lower, upper = torch.quantile(self._draws, q, dim=0, interpolation="nearest")
        return lower, upper
