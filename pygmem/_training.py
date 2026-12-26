"""Shared PyTorch training and inference helpers."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from math import isfinite
from numbers import Integral
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import Optimizer


@contextmanager
def evaluating(module: nn.Module):
    """Restore each submodule's own mode, including frozen normalization layers."""
    modes = [(m, m.training) for m in module.modules()]
    try:
        module.eval()
        yield
    finally:
        for m, training in modes:
            m.training = training


def identity(x: Tensor) -> Tensor:
    return x


LINKS = {"gaussian": identity, "bernoulli": torch.sigmoid, "poisson": torch.exp}
type Criterion = Callable[[Tensor, Tensor], Tensor]
type Strategy = Literal["joint", "alternating"]
type OptimizerFactory = Callable[..., Optimizer]


def validate_targets(y: Tensor, family: str) -> None:
    if not torch.isfinite(y).all():
        raise ValueError("Expected finite targets")
    if family == "poisson" and ((y < 0) | (y != y.floor())).any():
        raise ValueError("Poisson targets must be nonnegative integers")
    if family == "bernoulli" and ((y != 0) & (y != 1)).any():
        raise ValueError("Bernoulli targets must be binary")


def response(scores: Tensor, link: Callable[[Tensor], Tensor]) -> Tensor:
    pred = link(scores)
    if not torch.isfinite(pred).all():
        raise FloatingPointError("Non-finite prediction. Check features, dtype and learning rate.")
    return pred


def mean_loss(
    scores: Tensor, target: Tensor, link: Callable[[Tensor], Tensor], criterion: Criterion | None
) -> Tensor:
    """Custom criteria return a mean on the response scale. Defaults use logits."""
    if scores.shape != target.shape:
        raise ValueError("Scores and targets must have the same shape")
    target = target.to(scores)
    if criterion is not None:
        loss = criterion(response(scores, link), target)
        if loss.ndim:
            raise ValueError("Custom criterion must return a scalar mean")
        return loss
    if link is torch.sigmoid:
        return F.binary_cross_entropy_with_logits(scores, target)
    if link is torch.exp:
        return F.poisson_nll_loss(scores, target)
    return 0.5 * F.mse_loss(link(scores), target)


def validate_training(
    epochs: int, block_size: int, strategy: Strategy, lr: float, lr_effects: float
) -> None:
    """Reject invalid settings before either estimator resets fitted parameters."""
    if strategy not in ("joint", "alternating"):
        raise ValueError("Expected strategy='joint' or 'alternating'")
    if any(not isinstance(n, Integral) or n < 1 for n in (epochs, block_size)):
        raise ValueError("Expected positive integers for epochs and block_size")
    if any(not isfinite(rate) or rate < 0 for rate in (lr, lr_effects)):
        raise ValueError("Expected finite nonnegative learning rates")


def optimize(
    losses: Callable[[], Iterator[Tensor]],
    shared: list[nn.Parameter],
    individual: list[nn.Parameter],
    *,
    epochs: int,
    lr: float,
    lr_effects: float,
    strategy: Strategy,
    block_size: int,
    optimizer: OptimizerFactory,
) -> None:
    """Run one pass per epoch jointly, or one per nonempty parameter block."""
    if not shared and not individual:
        raise ValueError("No trainable parameters")
    params = [{"params": shared, "lr": lr}, {"params": individual, "lr": lr_effects}]
    opt = optimizer(params, lr=lr)
    blocks = [shared + individual] if strategy == "joint" else [shared, individual]
    for active in _schedule(blocks, epochs, block_size):
        for loss in losses():
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite objective. Check features and learning rate.")
            # Inactive grads must stay None, otherwise Adam updates their momentum.
            opt.zero_grad(set_to_none=True)
            loss.backward(inputs=active)
            grads = [p.grad for p in active if p.grad is not None]
            if grads and not torch.isfinite(nn.utils.get_total_norm(grads)):
                raise FloatingPointError("Non-finite gradient")
            opt.step()


def _schedule(blocks: list[list[nn.Parameter]], epochs: int, block_size: int):
    for start in range(0, epochs, block_size):
        for active in filter(None, blocks):
            for _ in range(min(block_size, epochs - start)):
                yield active
