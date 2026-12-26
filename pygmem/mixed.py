"""Formula interface for Gaussian mixed models."""

import re
from typing import Self

import numpy as np
import pandas as pd
import torch
from patsy.build import build_design_matrices
from patsy.highlevel import dmatrix

from ._gaussian import conditional, cross, fit_gaussian


def _tensor(matrix) -> torch.Tensor:
    values = torch.tensor(np.asarray(matrix, dtype=np.float64))
    if not torch.isfinite(values).all():
        raise ValueError("Model variables must be finite")
    return values


class MixedModel:
    """Gaussian maximum likelihood with one grouping factor and correlated coefficients.

    Use a trusted formula such as `weight ~ week + gender + (1 + week | id)`.
    Patsy evaluates the fixed and random designs. Missing values are rejected.
    """

    def __init__(self, formula: str, family: str = "gaussian"):
        if family != "gaussian":
            raise ValueError("MixedModel currently supports only the gaussian family")
        match = re.fullmatch(r"\s*(\w+)\s*~\s*([^|]*?)\s*\+\s*\(([^|]+)\|\s*(\w+)\s*\)\s*", formula)
        if not match:
            raise ValueError("Expected a formula like 'y ~ x + (1 + x | group)'")
        self.formula = formula
        self.target, self._fixed, self._random, self.group = match.groups()
        self._random = self._random.strip()
        self._designs = None

    def _labels(self, frame: pd.DataFrame) -> pd.Index:
        ids = pd.Index(frame[self.group])
        if ids.hasnans:
            raise ValueError("Missing group labels")
        return ids

    def fit(self, data: pd.DataFrame) -> Self:
        """Estimate coefficients and variance components by ML, without REML."""
        ids = self._labels(data)
        codes, labels = ids.factorize()
        if len(labels) < 2 or len(labels) == len(data):
            raise ValueError("Need at least two groups and repeated measurements")
        fixed, random = [
            dmatrix(term, data, NA_action="raise") for term in (self._fixed, self._random)
        ]
        x, z, y = _tensor(fixed), _tensor(random), _tensor(data[self.target])
        if not x.size(1) or not z.size(1) or torch.linalg.matrix_rank(x) < x.size(1):
            raise ValueError("Expected nonempty designs and full-rank fixed effects")
        if torch.linalg.matrix_rank(torch.column_stack((x, y))) == x.size(1):
            raise ValueError("No residual variation after fitting fixed effects")
        beta, noise, root, zz, zr, loglik = fit_gaussian(
            x, y, z, torch.from_numpy(codes), len(labels)
        )
        self._designs = (fixed.design_info, random.design_info)
        self._root, self._zz, self._zr = root, zz, zr
        self._beta, self.groups_ = beta, labels
        self.coef_ = pd.Series(beta.numpy().copy(), index=fixed.design_info.column_names)
        self.covariance_ = (noise * root @ root.T).numpy()
        self.residual_variance_ = noise.item()
        self.log_likelihood_ = loglik
        self.random_effects_ = pd.DataFrame(
            conditional(zz, zr, root).numpy(), index=labels, columns=random.design_info.column_names
        )
        return self

    def _design(self, frame):
        matrices = build_design_matrices(self._designs, frame, NA_action="raise")
        return tuple(_tensor(matrix) for matrix in matrices)

    def predict(
        self, data: pd.DataFrame, *, history: pd.DataFrame | None = None, population: bool = False
    ) -> np.ndarray:
        """Predict in row order. Unseen groups start at the population mean.

        History adds labeled observations to any training data for the group,
        without changing the fitted model. Do not repeat training observations.
        """
        if self._designs is None:
            raise RuntimeError("Call fit before predict")
        if population and history is not None:
            raise ValueError("Population predictions cannot use history")
        if data.empty:
            return np.empty(0)
        x, z = self._design(data)
        mean = x @ self._beta
        if population:
            return mean.numpy()

        ids = self._labels(data)
        labels = ids.unique()
        # Missing labels index the final zero row, the prior for an unseen group.
        lookup = self.groups_.get_indexer(labels)
        zz = torch.nn.functional.pad(self._zz, (0, 0, 0, 0, 0, 1))[lookup]
        zr = torch.nn.functional.pad(self._zr, (0, 0, 0, 1))[lookup]
        if history is not None and not history.empty:
            index = torch.from_numpy(labels.get_indexer(self._labels(history)))
            keep = index >= 0
            hx, hz = self._design(history)
            residuals = _tensor(history[self.target]) - hx @ self._beta
            zz += cross(hz[keep], hz[keep], index[keep], len(labels))
            zr += cross(hz[keep], residuals[keep, None], index[keep], len(labels)).squeeze(-1)
        effects = conditional(zz, zr, self._root)[labels.get_indexer(ids)]
        return (mean + (z * effects).sum(dim=1)).numpy()

    def summary(self) -> pd.Series:
        """Return fixed effects and fit statistics. See covariance_ for the random covariance."""
        if self._designs is None:
            raise RuntimeError("Call fit before summary")
        return pd.concat(
            [
                self.coef_,
                pd.Series(
                    {
                        "residual_variance": self.residual_variance_,
                        "log_likelihood": self.log_likelihood_,
                    }
                ),
            ]
        )
