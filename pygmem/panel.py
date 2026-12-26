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

    def _design(self, z: Tensor) -> Tensor:
        if z.ndim != 2 or not len(z) or z.size(1) != self.q:
            raise ValueError("Expected a nonempty design with one column per random coefficient")
        return z @ factor(self.raw, self.q)

    def covariance(self, z: Tensor) -> Tensor:
        """Return Z D Z' plus independent observation noise."""
        a = self._design(z)
        identity = torch.eye(len(z), device=z.device, dtype=z.dtype)
        return a @ a.T + (2 * self.log_noise).exp() * identity

    def _condition(self, residuals: Tensor, a: Tensor) -> tuple[Tensor, Tensor]:
        # Solve in coefficient space. Promote before forming products so the
        # unit diagonal survives long grids with large time coordinates.
        eye = torch.eye(self.q, device=a.device, dtype=a.dtype)
        chol = torch.linalg.cholesky(eye + a.T @ a)
        weights = torch.cholesky_solve(a.T @ residuals.T, chol)
        return weights.T, chol.diag().log().sum()

    def forward(self, residuals: Tensor, z: Tensor) -> Tensor:
        """Mean negative marginal log likelihood per trajectory, up to a constant."""
        a = self._design(z)
        if residuals.ndim != 2 or not len(residuals) or residuals.size(1) != len(z):
            raise ValueError("Expected one residual per occasion and at least one group")
        noise = self.log_noise.double().exp()
        a, r = a.double() / noise, residuals.double() / noise
        weights, logdet = self._condition(r, a)
        # Penalized residuals avoid cancellation in the Woodbury quadratic form.
        energy = (r - weights @ a.T).square().sum() + weights.square().sum()
        loss = len(z) * self.log_noise.double() + logdet + 0.5 * energy / len(r)
        return loss.to(torch.promote_types(residuals.dtype, z.dtype))

    def forecast(self, mean: Tensor, history: Tensor, z: Tensor) -> Tensor:
        """Condition full mean curves on observed prefixes. Return only future means."""
        a = self._design(z)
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
        mean = mean.to(torch.promote_types(mean.dtype, z.dtype))
        if not k:
            return mean
        noise = self.log_noise.double().exp()
        r = (history.double() - mean[:, :k].double()) / noise
        weights, _ = self._condition(r, a[:k].double() / noise)
        return mean[:, k:] + (weights @ a[k:].double().T).to(mean)
