"""Observation models for one raw score per row."""

from math import isfinite
from typing import Literal

import torch
from torch import Tensor, nn
from torch.distributions import Bernoulli as BernoulliDistribution
from torch.distributions import Normal
from torch.distributions import Poisson as PoissonDistribution

type Scale = float | Literal["learned"]


def _check_scale(scale: Scale) -> None:
    if scale != "learned" and (not isfinite(scale) or scale <= 0):
        raise ValueError("Expected a positive finite scale or 'learned'")


class Gaussian(nn.Module):
    """Normal observations with a fixed or trainable residual standard deviation."""

    name = "gaussian"

    def __init__(self, scale: Scale = 1.0):
        super().__init__()
        _check_scale(scale)
        self.initial_scale = scale
        self.log_scale: nn.Parameter | None = None
        self._scale: Tensor
        if scale == "learned":
            self.log_scale = nn.Parameter(torch.zeros(()))
        else:
            self.register_buffer("_scale", torch.tensor(float(scale)), persistent=False)

    @property
    def scale(self) -> Tensor:
        """Residual standard deviation in response units."""
        return self._scale if self.log_scale is None else self.log_scale.exp()

    def distribution(self, scores: Tensor) -> Normal:
        return Normal(scores, self.scale)


class Poisson(nn.Module):
    """Count observations with a log link."""

    name = "poisson"

    def distribution(self, scores: Tensor) -> PoissonDistribution:
        return PoissonDistribution(scores.exp())


class Bernoulli(nn.Module):
    """Binary observations with a logit link."""

    name = "bernoulli"

    def distribution(self, scores: Tensor) -> BernoulliDistribution:
        return BernoulliDistribution(logits=scores)


type Family = Gaussian | Poisson | Bernoulli


def _family(value: str | Family) -> Family:
    if isinstance(value, Gaussian | Poisson | Bernoulli):
        return value
    match value:
        case "gaussian":
            return Gaussian()
        case "poisson":
            return Poisson()
        case "bernoulli":
            return Bernoulli()
        case _:
            raise ValueError(f"Unknown family: {value}")


def _log_prob(family: Family, scores: Tensor, y: Tensor) -> Tensor:
    """Keep the Poisson log rate even when exp(score) underflows to zero."""
    y = y.to(scores)
    if isinstance(family, Poisson):
        return y * scores - scores.exp() - torch.lgamma(y + 1)
    return family.distribution(scores).log_prob(y)
