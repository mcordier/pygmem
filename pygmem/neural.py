"""Neural mixed models with crossed latent transformations."""

from collections.abc import Mapping, Sequence
from math import isfinite
from typing import Self

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ._training import evaluating
from .effects import RandomEffect, _apply_effect

type Groups = Mapping[str, Sequence[str | int] | np.ndarray | pd.Series | Tensor]


def _labels(values, n: int) -> pd.Index:
    if isinstance(values, Tensor):
        values = values.detach().cpu().numpy()
    if np.ndim(values) != 1:
        raise ValueError("Expected one group label per row")
    labels = pd.Index(values)
    if (
        len(labels) != n
        or labels.hasnans
        or labels.inferred_type not in {"integer", "string", "empty"}
    ):
        raise ValueError("Expected one integer or string group label per row")
    return labels


def _upgrade_shifts(module, state, prefix, *args):
    """Read additive checkpoints saved before effects had an explicit kind."""
    extra = state.get(prefix + "_extra_state")
    if extra is None or "widths" in extra:
        return
    effects = [(*e, "intercept") for e in extra["effects"]]
    widths = (effects[0][1],) * 2 if extra["labels"] else None
    state[prefix + "_extra_state"] = dict(extra, widths=widths, effects=effects)
    for i in range(len(extra["labels"])):
        state[f"{prefix}coefficients.{i}"] = state.pop(f"{prefix}shifts.{i}")


class NeuralMixedModel(nn.Module):
    """Apply each effect to the same encoded input, then decode one score per row.

    The default shared path is the identity. Supply a linear projection to
    learn a shared matrix, including transformations between different widths.
    """

    def __init__(
        self,
        encoder: nn.Module,
        effects: Sequence[RandomEffect],
        decoder: nn.Module,
        family: str = "gaussian",
        *,
        projection: nn.Linear | None = None,
        shared_l2: float | None = None,
    ):
        super().__init__()
        if family not in {"gaussian", "poisson", "bernoulli"}:
            raise ValueError(f"Unknown family: {family}")
        if len({e.name for e in effects}) != len(effects):
            raise ValueError("Use unique effect names")
        if shared_l2 is None:
            shared_l2 = 0.01 if any(e.scale is not None for e in effects) else 0.0
        if not isfinite(shared_l2) or shared_l2 < 0:
            raise ValueError("Expected a finite nonnegative shared_l2")
        self.encoder, self.decoder = encoder, decoder
        self.projection = projection if projection is not None else nn.Identity()
        self.effects = tuple(effects)
        self.family, self.shared_l2 = family, shared_l2
        self.coefficients = nn.ParameterList()
        self._labels: dict[str, pd.Index] = {}
        self._widths: tuple[int, int] | None = None
        self._device: Tensor
        self.register_buffer("_device", torch.empty(0), persistent=False)
        self.register_load_state_dict_pre_hook(_upgrade_shifts)

    def get_extra_state(self):
        return {
            "family": self.family,
            "effects": [(e.name, e.dim, e.scale, e.kind) for e in self.effects],
            "labels": {name: index.tolist() for name, index in self._labels.items()},
            "widths": self._widths,
        }

    def set_extra_state(self, state):
        if state["family"] != self.family or state["effects"] != self.get_extra_state()["effects"]:
            raise ValueError("Checkpoint family or effect configuration does not match")
        self._initialize({k: pd.Index(v) for k, v in state["labels"].items()}, state["widths"])

    def _initialize(self, labels: dict[str, pd.Index], widths: tuple[int, int] | None):
        self.coefficients = nn.ParameterList(
            [
                nn.Parameter(self._device.new_zeros(len(labels[e.name]), *e.shape(*widths)))
                for e in self.effects
                if widths is not None
            ]
        )
        self._labels, self._widths = labels, widths

    def _codes(self, groups: Groups, x: Tensor, *, fit: bool = False) -> list[Tensor]:
        if set(groups) != {e.name for e in self.effects}:
            raise ValueError("Provide labels for each declared effect")
        labels = {key: _labels(value, len(x)) for key, value in groups.items()}
        if fit and self.effects:
            with evaluating(self), torch.no_grad():
                h = self._encode(x[:1])
                widths = (h.size(1), self.projection(h).size(1))
            self._initialize({key: value.unique() for key, value in labels.items()}, widths)
        elif self.effects and not self._labels:
            raise RuntimeError("Call fit before predicting with group labels")
        return [
            torch.as_tensor(
                self._labels[e.name].get_indexer(labels[e.name]), device=self._device.device
            )
            for e in self.effects
        ]

    def _encode(self, x: Tensor) -> Tensor:
        h = self.encoder(x)
        if self.effects and (h.ndim != 2 or h.size(0) != len(x) or not h.size(1)):
            raise ValueError("Encoder must return a nonempty feature vector per row")
        return h

    def _scores(self, x: Tensor, codes: list[Tensor] | None) -> Tensor:
        h = self._encode(x)
        latent = self.projection(h)
        if codes is not None:
            for weight, idx in zip(self.coefficients, codes, strict=True):
                latent = latent + _apply_effect(h, weight, idx)
        scores = self.decoder(latent)
        if scores.shape not in {(len(x),), (len(x), 1)}:
            raise ValueError("Decoder must return one score per row")
        return scores.reshape(-1)

    def forward(self, x: Tensor, groups: Groups | None = None) -> Tensor:
        """Return raw scores. Omit groups to set every latent effect to zero."""
        codes = None if groups is None else self._codes(groups, x)
        return self._scores(x, codes)

    def loss(self, scores: Tensor, y: Tensor) -> Tensor:
        """Sum of negative log likelihood and prior penalty, up to constants."""
        if scores.shape != y.shape:
            raise ValueError("Scores and targets must have the same shape")
        if self.family == "bernoulli":
            nll = F.binary_cross_entropy_with_logits(scores, y, reduction="sum")
        elif self.family == "poisson":
            nll = F.poisson_nll_loss(scores, y, reduction="sum")
        else:
            nll = 0.5 * (scores - y).square().sum()
        for effect, weight in zip(self.effects, self.coefficients, strict=True):
            if effect.scale is not None:
                nll = nll + 0.5 * (weight / effect.scale).square().sum()
        if self.shared_l2:
            for p in self._shared_parameters():
                nll = nll + 0.5 * self.shared_l2 * p.square().sum()
        return nll

    def _shared_parameters(self):
        individual = set(self.coefficients)
        return [p for p in self.parameters() if p.requires_grad and p not in individual]

    def fit(
        self, x: Tensor, y: Tensor, groups: Groups, *, epochs: int = 200, lr: float = 0.01
    ) -> Self:
        """Run full-batch Adam. Reuse network weights and reset group effects on each fit."""
        if not len(x) or epochs < 1 or y.shape != (len(x),) or not torch.isfinite(y).all():
            raise ValueError("Provide finite targets of shape (rows,) and positive epochs")
        if self.family == "poisson" and ((y < 0) | (y != y.floor())).any():
            raise ValueError("Poisson targets must be nonnegative integers")
        if self.family == "bernoulli" and ((y != 0) & (y != 1)).any():
            raise ValueError("Bernoulli targets must be binary")
        codes = self._codes(groups, x, fit=True)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        for _ in range(epochs):
            optimizer.zero_grad()
            scores = self._scores(x, codes)
            loss = self.loss(scores, y.to(scores)) / len(x)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite objective. Check features and learning rate.")
            loss.backward()
            optimizer.step()
        return self

    @torch.inference_mode()
    def predict(self, x: Tensor, groups: Groups | None = None) -> Tensor:
        """Return conditional means. Missing history uses zero shifts, without marginalization."""
        with evaluating(self):
            scores = self(x, groups)
            if self.family == "bernoulli":
                return scores.sigmoid()
            if self.family == "poisson":
                return scores.exp()
            return scores
