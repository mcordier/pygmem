"""Mean-field inference for transformations shared across a label's rows."""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from .effects import RandomEffect, _apply_effect


class MeanField(nn.Module):
    """Scale parameters for one factor. The model stores the coefficient means."""

    def __init__(self, effect: RandomEffect, means: Tensor):
        super().__init__()
        shape = means.shape[1:]
        self.log_prior: Tensor
        if effect.scale == "learned":
            diagonal = effect.prior and effect.prior.covariance == "diagonal"
            self.log_prior = nn.Parameter(means.new_zeros(shape if diagonal else ()))
        else:
            self.register_buffer("log_prior", means.new_tensor(effect.scale).log())
        self.log_std = nn.Parameter(self.log_prior.detach().expand_as(means).clone())

    def prior(self) -> Normal:
        std = self.log_prior.exp().expand(self.log_std.shape[1:])
        return Normal(torch.zeros_like(std), std)

    def posterior(self, means: Tensor) -> Normal:
        return Normal(means, self.log_std.exp())

    def select(self, means: Tensor, indices: Tensor) -> Normal:
        """Use a separate prior draw for every distinct unseen label (index -1)."""
        known = (indices >= 0).view(-1, *([1] * (means.ndim - 1)))
        loc = torch.where(known, means[indices], 0.0)
        log_std = torch.where(known, self.log_std[indices], self.log_prior)
        return Normal(loc, log_std.exp())

    def kl(self, means: Tensor) -> Tensor:
        """Sum over labels and coefficients, including the scale normalization."""
        log_ratio = 2 * (self.log_std - self.log_prior)
        return 0.5 * ((means / self.log_prior.exp()).square() + log_ratio.expm1() - log_ratio).sum()


def linear_variance(
    decoder: nn.Module, h: Tensor, codes: list[Tensor], weights: Sequence[Normal]
) -> Tensor:
    """Propagate independent coefficient variances through an affine decoder."""
    variances = [
        _apply_effect(h.square(), w.variance, idx) for w, idx in zip(weights, codes, strict=True)
    ]
    latent = torch.stack(variances).sum(0)
    if isinstance(decoder, nn.Linear):
        latent = latent @ decoder.weight.square().T
    return latent.flatten()
