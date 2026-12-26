"""Group-specific transformations of a common representation."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .families import Scale, _check_scale

type Kind = Literal["intercept", "slope", "affine"]


@dataclass(frozen=True)
class NormalPrior:
    """Learn one population scale per factor or per coefficient."""

    covariance: Literal["isotropic", "diagonal"] = "isotropic"

    def __post_init__(self):
        if self.covariance not in ("isotropic", "diagonal"):
            raise ValueError("Expected isotropic or diagonal covariance")


@dataclass(frozen=True)
class RandomEffect:
    """Group transformation with a fixed scale, a learned prior or no penalty."""

    name: str
    dim: int | None = None
    scale: Scale | None | Literal["default"] = "default"
    kind: Kind = "intercept"
    prior: NormalPrior | None = None

    def __post_init__(self):
        if not self.name or (self.dim is not None and self.dim < 1):
            raise ValueError("Provide a group name and positive dimension")
        if self.scale == "default":
            object.__setattr__(self, "scale", 1.0 if self.prior is None else "learned")
        elif self.prior is not None:
            raise ValueError("Specify either prior or scale")
        elif self.scale is not None:
            _check_scale(self.scale)
        if self.kind not in {"intercept", "slope", "affine"}:
            raise ValueError(f"Unknown effect kind: {self.kind}")

    def shape(self, inputs: int, outputs: int) -> tuple[int, ...]:
        """Shape per label. For affine effects the final column holds the bias."""
        if self.dim is not None and self.dim != outputs:
            raise ValueError("Effect dimension must match the shared output width")
        if self.kind == "intercept":
            return (outputs,)
        return outputs, inputs + int(self.kind == "affine")


def _apply_effect(x: Tensor, weights: Tensor, ids: Tensor) -> Tensor:
    """Apply one coefficient block per row. Code -1 has zero contribution."""
    index = ids.clamp_min(0)
    if weights.ndim == 2:
        out = weights[index]
    else:
        if weights.size(2) == x.size(1) + 1:
            x = F.pad(x, (0, 1), value=1)
        if len(x) * weights.size(1) * weights.size(2) > 2**23:
            # Avoid materializing a full matrix per observation for wide layers.
            order = index.argsort()
            labels, counts = index[order].unique_consecutive(return_counts=True)
            blocks = x[order].split(counts.tolist())
            parts = [F.linear(b, w) for b, w in zip(blocks, weights[labels].unbind(), strict=True)]
            out = torch.cat(parts)[order.argsort()]
        else:
            out = torch.bmm(weights[index], x.unsqueeze(-1)).squeeze(-1)
    return out.masked_fill((ids < 0).unsqueeze(1), 0)


class MixedLinear(nn.Linear):
    """Torch layer with shared weights and one zero-initialized effect per group.

    Pass a matrix of features and integer codes in [0, n_groups). Omit codes
    or use -1 for population predictions. Your training loop controls penalties.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        n_groups: int,
        *,
        kind: Kind = "affine",
        bias: bool = True,
    ):
        super().__init__(in_features, out_features, bias=bias)
        if n_groups < 1:
            raise ValueError("Expected a positive group count")
        shape = RandomEffect("group", kind=kind).shape(in_features, out_features)
        self.coefficients = nn.Parameter(self.weight.new_zeros(n_groups, *shape))

    def forward(self, input: Tensor, groups: Tensor | None = None) -> Tensor:
        if input.ndim != 2 or input.size(1) != self.in_features:
            raise ValueError("Expected a feature matrix with in_features columns")
        shared = super().forward(input)
        if groups is None:
            return shared
        if groups.shape != (len(input),) or groups.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected one integer group code per row")
        if ((groups < -1) | (groups >= len(self.coefficients))).any():
            raise ValueError("Invalid group code")
        return shared + _apply_effect(input, self.coefficients, groups)
