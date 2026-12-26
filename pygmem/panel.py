"""Exact Gaussian marginal training and conditioning on a shared observation grid."""

import torch
from torch import Tensor, nn

from ._gaussian import factor


class GaussianPanel(nn.Module):
    """Gaussian likelihood for groups observed on a common grid of T occasions.

    Feed residuals of shape (groups, T) from any shared predictor. The design
    Z has shape (T, q), with one column per random coefficient. It may itself
    be the output of a differentiable time transformation.
    """

    def __init__(self, q: int):
        super().__init__()
        if q < 0:
            raise ValueError("The number of random coefficients must be nonnegative")
        self.q = q
        rows, cols = torch.tril_indices(q, q)
        self.raw = nn.Parameter(torch.eye(q)[rows, cols])
        self.log_noise = nn.Parameter(torch.tensor(-1.5))

    def covariance(self, z: Tensor) -> Tensor:
        """Return Z D Z' plus independent observation noise."""
        if z.ndim != 2 or z.size(1) != self.q:
            raise ValueError("Expected one design column per random coefficient")
        a = z @ factor(self.raw, self.q)
        identity = torch.eye(len(z), device=z.device, dtype=z.dtype)
        return a @ a.T + (2 * self.log_noise).exp() * identity

    def forward(self, residuals: Tensor, z: Tensor) -> Tensor:
        """Mean negative marginal log likelihood per trajectory, up to a constant."""
        if residuals.ndim != 2 or residuals.size(1) != len(z):
            raise ValueError("Expected one residual per occasion and group")
        chol = torch.linalg.cholesky(self.covariance(z))
        white = torch.linalg.solve_triangular(chol, residuals.T, upper=False)
        return chol.diag().log().sum() + 0.5 * white.square().sum(0).mean()

    def forecast(self, mean: Tensor, history: Tensor, z: Tensor) -> Tensor:
        """Condition full mean curves on observed prefixes. Return only future means."""
        if (
            mean.ndim != 2
            or mean.size(1) != len(z)
            or history.ndim != 2
            or len(history) != len(mean)
        ):
            raise ValueError("Expected aligned mean curves and histories")
        k = history.size(1)
        if k > len(z):
            raise ValueError("History extends beyond the observation grid")
        if not k:
            return mean
        v = self.covariance(z)
        gain = torch.linalg.solve(v[:k, :k], v[:k, k:])
        return mean[:, k:] + (history - mean[:, :k]) @ gain
