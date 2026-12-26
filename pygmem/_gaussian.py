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
    # Bound the temporary outer products independently of the row count.
    chunk = max(1, 2**20 // (z.size(1) * values.size(1)))
    for start in range(0, len(z), chunk):
        rows = slice(start, start + chunk)
        out.index_add_(0, index[rows], z[rows, :, None] * values[rows, None, :])
    return out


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
    logdet = 2 * chol.diagonal(dim1=-2, dim2=-1).log().sum()
    return _likelihood(weighted, logdet, n)


def _likelihood(weighted: Tensor, logdet: Tensor, n: int):
    beta = torch.linalg.solve(weighted[:-1, :-1], weighted[:-1, -1])
    variance = (weighted[-1, -1] - weighted[-1, :-1] @ beta) / n
    nll = (logdet + n * (math.log(2 * math.pi) + 1 + variance.log())) / 2
    return nll, beta, variance


def _check_identifiable(zz: Tensor, n: int) -> None:
    """Check that group covariances separate all coefficients and the noise."""
    groups, q, _ = zz.shape
    # A full-rank block determines D once a residual direction identifies noise.
    if q == 1 or (n > groups * q and (torch.linalg.matrix_rank(zz) == q).any()):
        return

    # Gram matrix of the derivatives of I * noise + Z D Z', summed over
    # groups. Use Z'Z so no observation-sized matrix is needed.
    rows, cols = torch.tril_indices(q, q)
    i, j = rows[:, None], cols[:, None]
    products = zz.flatten(1)
    pairs = (products.T @ products).reshape(q, q, q, q)
    gram = 0.5 * (pairs[i, rows, j, cols] + pairs[i, cols, j, rows])
    trace = zz.sum(0)[rows, cols]
    # Remove the projection on the noise derivative I (squared norm n).
    if torch.linalg.matrix_rank(gram - trace.outer(trace) / n) < len(rows):
        raise ValueError("Random covariance and residual variance are not identifiable")


def fit_gaussian(x: Tensor, y: Tensor, z: Tensor, index: Tensor, groups: int):
    """Fit by maximum likelihood using only small sufficient statistics per iteration."""
    n, q = z.shape
    # Profile a small residual instead of subtracting two O(mean(y)^2) terms.
    offset = torch.linalg.lstsq(x, y).solution
    residual = y - x @ offset
    if residual.norm() <= 16 * torch.finfo(y.dtype).eps * y.norm():
        raise ValueError("No residual variation after fitting fixed effects")
    a = torch.column_stack((x, residual))
    gram = a.T @ a
    za = cross(z, a, index, groups)
    zz = cross(z, z, index, groups)
    _check_identifiable(zz, n)

    def evaluate(params):
        if q > 1:
            return profile(gram, za, zz, factor(params, q), n)
        # Optimize the variance ratio directly. In root coordinates zero is
        # stationary even when increasing the variance improves the fit.
        v = params[0]
        u = za[:, 0]
        correction = u.T @ (u * (v / (1 + v * zz[:, 0])))
        return _likelihood(gram - correction, torch.log1p(v * zz).sum(), n)

    def objective(values):
        params = torch.tensor(values, requires_grad=True)
        loss, _, _ = evaluate(params)
        (grad,) = torch.autograd.grad(loss, params)
        return loss.item(), grad.numpy()

    rows, cols = torch.tril_indices(q, q)
    bounds = [(0.0, None)] if q == 1 else None
    result = minimize(
        objective,
        (rows == cols).double().numpy(),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-12, "gtol": 1e-7, "maxls": 50},
    )
    if not result.success and str(result.message).startswith("ABNORMAL"):
        # A Wolfe line search can stall at machine precision. Retry from the
        # last iterate with a derivative-free search on the same likelihood.
        result = minimize(
            lambda values: evaluate(torch.from_numpy(values))[0].item(),
            result.x,
            method="Powell",
            bounds=bounds,
            options={"ftol": 1e-12, "xtol": 1e-8},
        )
    if not result.success:
        raise RuntimeError(f"Gaussian fit failed: {result.message}")
    params = torch.from_numpy(result.x)
    loss, beta, variance = evaluate(params)
    if not torch.isfinite(loss) or variance <= 0:
        raise RuntimeError("Gaussian fit produced an invalid likelihood")
    root = factor(params.sqrt() if q == 1 else params, q)
    zr = za[:, :, -1] - za[:, :, :-1] @ beta
    return beta + offset, variance, root, zz, zr, -loss.item()
