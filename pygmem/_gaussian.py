"""Gaussian mixed models in residual variance units.

For each group the scaled marginal covariance is I + Z L L' Z'.
Woodbury and the determinant lemma reduce solves to the random-effect dimension.
"""

import math

import torch
from scipy.optimize import minimize
from torch import Tensor


def cross(z: Tensor, values: Tensor, index: Tensor, groups: int) -> Tensor:
    """Return Z' values per group, allowing unequal row counts."""
    out = z.new_zeros(groups, z.size(1), values.size(1))
    return out.index_add_(0, index, z.unsqueeze(2) * values.unsqueeze(1))


def factor(params: Tensor, q: int) -> Tensor:
    """Unpack the lower triangle. Zero diagonal entries allow a boundary fit."""
    rows, cols = torch.tril_indices(q, q, device=params.device)
    return params.new_zeros(q, q).index_put((rows, cols), params)


def precision_root(zz: Tensor, root: Tensor) -> Tensor:
    q = root.size(0)
    identity = torch.eye(q, dtype=root.dtype, device=root.device)
    return torch.linalg.cholesky(identity + root.T @ zz @ root)


def conditional(zz: Tensor, zr: Tensor, root: Tensor) -> Tensor:
    """Means of the random effects given group cross-products and residuals."""
    rhs = root.T @ zr.unsqueeze(-1)
    return (root @ torch.cholesky_solve(rhs, precision_root(zz, root))).squeeze(-1)


def profile(gram: Tensor, za: Tensor, zz: Tensor, root: Tensor, n: int):
    """Profile fixed effects and noise out of the negative log likelihood."""
    chol = precision_root(zz, root)
    scaled = torch.linalg.solve_triangular(chol, root.T @ za, upper=False).flatten(0, 1)
    weighted = gram - scaled.T @ scaled  # [X y]' V^-1 [X y]
    beta = torch.linalg.solve(weighted[:-1, :-1], weighted[:-1, -1])
    variance = (weighted[-1, -1] - weighted[-1, :-1] @ beta) / n
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum()
    nll = (logdet + n * (math.log(2 * math.pi) + 1 + variance.log())) / 2
    return nll, beta, variance


def fit_gaussian(x: Tensor, y: Tensor, z: Tensor, index: Tensor, groups: int):
    """Fit by maximum likelihood using only small sufficient statistics per iteration."""
    n, q = z.shape
    a = torch.column_stack((x, y))
    gram = a.T @ a
    za = cross(z, a, index, groups)
    zz = cross(z, z, index, groups)

    def evaluate(params):
        return profile(gram, za, zz, factor(params, q), n)

    def objective(values):
        params = torch.tensor(values, requires_grad=True)
        loss, _, _ = evaluate(params)
        (grad,) = torch.autograd.grad(loss, params)
        return loss.item(), grad.numpy()

    rows, cols = torch.tril_indices(q, q)
    result = minimize(objective, (rows == cols).double().numpy(), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Gaussian fit failed: {result.message}")
    params = torch.from_numpy(result.x)
    loss, beta, variance = evaluate(params)
    root = factor(params, q)
    zr = za[:, :, -1] - za[:, :, :-1] @ beta
    return beta, variance, root, zz, zr, -loss.item()
