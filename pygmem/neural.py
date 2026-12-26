"""Neural mixed models with crossed latent transformations."""

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Integral, Real
from typing import Literal, Self, cast

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.distributions import Normal

from ._training import (
    LINKS,
    Criterion,
    OptimizerFactory,
    Strategy,
    evaluating,
    mean_loss,
    optimize,
    response,
    validate_targets,
    validate_training,
)
from ._variational import MeanField, linear_variance
from .effects import RandomEffect, _apply_effect
from .families import Family, Gaussian, _family
from .prediction import Predictive

type Groups = Mapping[str, Sequence[str | int] | np.ndarray | pd.Series | Tensor]


def _check_samples(n: int) -> None:
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("Expected a positive integer for n_samples")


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
        family: str | Family = "gaussian",
        *,
        estimation: Literal["point", "variational"] = "point",
        criterion: Criterion | None = None,
        projection: nn.Linear | None = None,
        shared_l2: float | None = None,
    ):
        super().__init__()
        self.observation = _family(family)
        self.family = self.observation.name
        self.estimation = estimation
        if estimation == "variational":
            if criterion is not None:
                raise ValueError("A custom criterion requires point estimation")
            if not effects or any(e.scale is None for e in effects):
                raise ValueError("Variational estimation requires effects with a prior scale")
        elif estimation == "point":
            if any(e.scale == "learned" for e in effects) or self._noise_spec == "learned":
                raise ValueError("Learned scales require variational estimation")
        else:
            raise ValueError(f"Unknown estimation method: {estimation}")
        if len({e.name for e in effects}) != len(effects):
            raise ValueError("Use unique effect names")
        if shared_l2 is None:
            penalized = estimation == "point" and any(e.scale is not None for e in effects)
            shared_l2 = 0.01 if penalized else 0.0
        if not isfinite(shared_l2) or shared_l2 < 0:
            raise ValueError("Expected a finite nonnegative shared_l2")
        self.criterion = criterion
        self.encoder, self.decoder = encoder, decoder
        self.projection = projection if projection is not None else nn.Identity()
        self.effects = tuple(effects)
        self.shared_l2 = shared_l2
        self._scales = nn.ModuleList()
        self.coefficients = nn.ParameterList()
        self._labels: dict[str, pd.Index] = {}
        self._widths: tuple[int, int] | None = None
        self._device: Tensor
        self.register_buffer("_device", torch.empty(0), persistent=False)
        self.register_load_state_dict_pre_hook(_upgrade_shifts)

    @property
    def _noise_spec(self):
        return self.observation.initial_scale if isinstance(self.observation, Gaussian) else None

    def get_extra_state(self):
        return {
            "family": self.family,
            "effects": [(e.name, e.dim, e.scale, e.kind) for e in self.effects],
            "estimation": self.estimation,
            "noise": self._noise_spec,
            "priors": [e.prior.covariance if e.prior else None for e in self.effects],
            "labels": {name: index.tolist() for name, index in self._labels.items()},
            "widths": self._widths,
        }

    def set_extra_state(self, state):
        expected = self.get_extra_state()
        state = state.copy()
        state.setdefault("estimation", "point")
        state.setdefault("noise", 1.0 if state["family"] == "gaussian" else None)
        state.setdefault("priors", [None] * len(state["effects"]))
        if any(
            state[k] != expected[k] for k in ("family", "effects", "estimation", "noise", "priors")
        ):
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
        if self.estimation == "variational":
            self._scales = nn.ModuleList(
                MeanField(self.effects[i], mean) for i, mean in enumerate(self.coefficients)
            )
        self._labels, self._widths = labels, widths

    def _group_labels(self, groups: Groups, n: int) -> dict[str, pd.Index]:
        if set(groups) != {e.name for e in self.effects}:
            raise ValueError("Provide labels for each declared effect")
        return {key: _labels(value, n) for key, value in groups.items()}

    def _codes(self, groups: Groups, x: Tensor, *, fit: bool = False) -> list[Tensor]:
        labels = self._group_labels(groups, len(x))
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
        return self._decode(self._encode(x), codes, list(self.coefficients))

    def _decode(self, h: Tensor, codes: list[Tensor] | None, weights: list[Tensor]) -> Tensor:
        latent = self.projection(h)
        if codes is not None:
            for weight, idx in zip(weights, codes, strict=True):
                latent = latent + _apply_effect(h, weight, idx)
        scores = self.decoder(latent)
        if scores.shape not in {(len(h),), (len(h), 1)}:
            raise ValueError("Decoder must return one score per row")
        return scores.reshape(-1)

    def forward(self, x: Tensor, groups: Groups | None = None) -> Tensor:
        """Return raw scores. Omit groups to set every latent effect to zero."""
        codes = None if groups is None else self._codes(groups, x)
        return self._scores(x, codes)

    def loss(self, scores: Tensor, y: Tensor) -> Tensor:
        """Summed data loss plus fixed penalties. A custom criterion returns a mean."""
        if self.estimation != "point":
            raise ValueError("A single score per row cannot represent the variational objective")
        nll = y.numel() * mean_loss(scores, y, LINKS[self.family], self.criterion)
        if (
            isinstance(self.observation, Gaussian)
            and self.criterion is None
            and self._noise_spec != 1
        ):
            nll = nll / self.observation.scale.square()
        # Before the first fit, population scores have no group coefficients to penalize.
        for i, weight in enumerate(self.coefficients):
            scale = self.effects[i].scale
            if isinstance(scale, Real):
                nll = nll + 0.5 * (weight / scale).square().sum()
        return self._regularize(nll)

    def _regularize(self, loss: Tensor) -> Tensor:
        if self.shared_l2:
            for p in self._network_parameters():
                loss = loss + 0.5 * self.shared_l2 * p.square().sum()
        return loss

    def _network_parameters(self) -> list[nn.Parameter]:
        excluded = (
            set(self.coefficients)
            | set(self._scales.parameters())
            | set(self.observation.parameters())
        )
        return [p for p in self.parameters() if p.requires_grad and p not in excluded]

    @property
    def _fields(self) -> Sequence[MeanField]:
        return cast(Sequence[MeanField], self._scales)

    def _factor(self, name: str) -> tuple[MeanField, Tensor]:
        if not self._fields:
            raise RuntimeError("Fit a variational model first")
        if name not in self._labels:
            raise KeyError(name)
        i = next(i for i, e in enumerate(self.effects) if e.name == name)
        return self._fields[i], self.coefficients[i]

    def prior(self, name: str) -> Normal:
        """Return the fitted population law, with one batch element per coefficient."""
        field, _ = self._factor(name)
        return field.prior()

    def posterior(self, name: str, label: str | int) -> Normal:
        """Return the diagonal Gaussian for a fitted label. Unknown labels raise KeyError."""
        field, means = self._factor(name)
        idx = cast(int, self._labels[name].get_loc(label))
        return Normal(means[idx], field.log_std[idx].exp())

    @property
    def _linear_gaussian(self) -> bool:
        return isinstance(self.observation, Gaussian) and type(self.decoder) in (
            nn.Identity,
            nn.Linear,
        )

    def _negative_elbo(self, x: Tensor, y: Tensor, codes: list[Tensor], n_samples: int) -> Tensor:
        h = self._encode(x)
        fields = list(zip(self._fields, self.coefficients, strict=True))
        weights = [field.posterior(m) for field, m in fields]
        kl = torch.stack([field.kl(m) for field, m in fields]).sum()
        if self._linear_gaussian:
            scores = self._decode(h, codes, list(self.coefficients))
            obs = self.observation.distribution(scores)
            var = linear_variance(self.decoder, h, codes, weights)
            nll = (0.5 * var / obs.variance - obs.log_prob(y.to(scores))).sum()
        else:

            def draw_loss():
                scores = self._decode(h, codes, [w.rsample() for w in weights])
                return -self.observation.distribution(scores).log_prob(y.to(scores)).sum()

            nll = torch.stack([draw_loss() for _ in range(n_samples)]).mean()
        return self._regularize(nll + kl)

    def fit(
        self,
        x: Tensor,
        y: Tensor,
        groups: Groups,
        *,
        epochs: int = 200,
        n_samples: int = 1,
        lr: float = 0.01,
        lr_effects: float | None = None,
        strategy: Strategy = "joint",
        block_size: int = 1,
        optimizer: OptimizerFactory = torch.optim.Adam,
    ) -> Self:
        """Fit full batches, reusing shared parameters and resetting individual effects.

        Alternating training makes block_size passes over each block in turn.
        Both strategies give each trainable parameter epochs updates.
        For variational fits, n_samples controls draws per label per gradient step.
        The linear Gaussian case has an analytic expectation.
        """
        if not len(x) or y.shape != (len(x),):
            raise ValueError("Provide nonempty targets of shape (rows,)")
        lr_effects = lr if lr_effects is None else lr_effects
        validate_training(epochs, block_size, strategy, lr, lr_effects)
        _check_samples(n_samples)
        if self.estimation == "point" and n_samples != 1:
            raise ValueError("Multiple samples require variational estimation")
        validate_targets(y, self.family)
        codes = self._codes(groups, x, fit=True)

        def losses():
            if self.estimation == "variational":
                yield self._negative_elbo(x, y, codes, n_samples) / len(x)
            else:
                yield self.loss(self._scores(x, codes), y) / len(x)

        local = [*self.coefficients, *(field.log_std for field in self._fields)]
        individual = set(local)
        shared = [p for p in self.parameters() if p.requires_grad and p not in individual]
        optimize(
            losses,
            shared,
            local,
            epochs=epochs,
            lr=lr,
            lr_effects=lr_effects,
            strategy=strategy,
            block_size=block_size,
            optimizer=optimizer,
        )
        with evaluating(self), torch.no_grad():
            response(self._scores(x, codes), LINKS[self.family])
        return self

    @torch.inference_mode()
    def predict(self, x: Tensor, groups: Groups | None = None) -> Tensor:
        """Predict at fitted coefficients or posterior means. Unknown effects are zero."""
        with evaluating(self):
            return response(self(x, groups), LINKS[self.family])

    @torch.inference_mode()
    def predictive(self, x: Tensor, groups: Groups, *, n_samples: int = 500) -> Predictive:
        """Integrate over posteriors for known labels and priors for new ones.

        Repeated labels share a draw, including unseen labels. Gaussian observations
        with an affine decoder use analytic moments. Other intervals use empirical
        quantiles of simulated observations, including response noise.
        """
        _check_samples(n_samples)
        if not self._fields:
            raise RuntimeError("Fit a variational model first")
        labels = self._group_labels(groups, len(x))
        codes, weights = [], []
        for e, field, means in zip(self.effects, self._fields, self.coefficients, strict=True):
            rows, unique = labels[e.name].factorize()
            idx = self._labels[e.name].get_indexer(unique)
            codes.append(torch.as_tensor(rows, device=means.device))
            weights.append(field.select(means, torch.as_tensor(idx, device=means.device)))

        with evaluating(self):
            h = self._encode(x)
            if self._linear_gaussian:
                mean = self._decode(h, codes, [w.mean for w in weights])
                var = linear_variance(self.decoder, h, codes, weights)
                noise = self.observation.distribution(mean).variance
                return Predictive(mean, var, noise)

            scores = torch.stack(
                [self._decode(h, codes, [w.sample() for w in weights]) for _ in range(n_samples)]
            )
            obs = self.observation.distribution(scores)
            if not torch.isfinite(obs.mean).all():
                raise FloatingPointError("Non-finite predictive mean")
            var, mean = torch.var_mean(obs.mean, dim=0, correction=0)
            return Predictive(mean, var, obs.variance.mean(0), obs.sample())
