"""Shared PyTorch training and inference helpers."""

from contextlib import contextmanager

from torch import nn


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
