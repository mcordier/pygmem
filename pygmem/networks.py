"""Networks retained for compatibility with the original GMEM interface."""

from itertools import pairwise

import torch
from torch import nn
from torch.nn import functional as F

from .effects import _apply_effect


class LinearRegression(nn.Module):
    """Shared affine map with small initial coefficients."""

    def __init__(self, n_X, n_y=1):
        super().__init__()
        self.linear = nn.Linear(n_X, n_y)
        nn.init.normal_(self.linear.weight, std=1e-3)
        nn.init.normal_(self.linear.bias, std=1e-3)

    def forward(self, x):
        return self.linear(x)


class LinearRandomEffects(nn.Module):
    """One scalar affine response per group, stored in embeddings."""

    def __init__(self, n_Z, n_group):
        super().__init__()
        self.embeddings1 = nn.Embedding(n_group, n_Z)
        self.embeddings2 = nn.Embedding(n_group, 1)
        for p in self.parameters():
            nn.init.normal_(p, std=1e-7)

    def forward(self, x, idx):
        return (x * self.embeddings1(idx)).sum(1, keepdim=True) + self.embeddings2(idx)


def _by_group(layers, features, ids):
    """Gather only active layers, preserving legacy names and per-layer gradients."""
    if isinstance(ids, str):
        return layers[ids](features)
    if not len(ids):
        return features.new_empty(0, layers["0"].out_features)
    labels, index = ids.unique(return_inverse=True)
    active = [layers[str(label)] for label in labels.tolist()]
    weights = torch.stack([layer.weight for layer in active])
    bias = torch.stack([layer.bias for layer in active])
    return _apply_effect(features, weights, index) + bias[index]


class LinearMixedEffects_fast(nn.Module):
    """Shared X coefficients and separate group-specific Z coefficients."""

    def __init__(self, n_X, n_Z, n_group, n_y=1):
        super().__init__()
        self.linear_f = LinearRegression(n_X, n_y)
        self.linears = nn.ModuleDict({str(i): nn.Linear(n_Z, n_y) for i in range(n_group)})
        for p in self.linears.parameters():
            nn.init.normal_(p, std=1e-7)

    def forward(self, x, z, idx):
        return self.linear_f(x) + _by_group(self.linears, z, idx)


class _MixedNetwork(nn.Module):
    """Expose the legacy parameter accessors without duplicate checkpoint entries."""

    linear_mixed_effects: LinearMixedEffects_fast

    @property
    def linear_f(self):
        return self.linear_mixed_effects.linear_f

    @property
    def linears(self):
        return self.linear_mixed_effects.linears


class BlockNet(_MixedNetwork):
    """Original fixed-width ReLU example with two latent features."""

    def __init__(self, n_X, n_Z, n_group, n_y=1):
        super().__init__()
        self.fc1 = nn.Linear(n_X, 10)
        self.fc2 = nn.Linear(10, 20)
        self.fc3 = nn.Linear(20, 2)
        self.linear_mixed_effects = LinearMixedEffects_fast(2, 2, n_group, n_y)

    def forward(self, x, z, idx):
        h = self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))
        return self.linear_mixed_effects(h, h, idx)


class MemeNet(_MixedNetwork):
    """Encode X and Z with shared weights, mix, then decode a scalar score.

    For a distinct Z width, the individual transform acts directly on Z.
    """

    def __init__(self, n_X, n_Z, n_group, enc_in=(1, 4), enc_out=(4, 30, 1)):
        super().__init__()
        if len(enc_in) < 2 or len(enc_out) < 2 or enc_in[0] != n_X or enc_out[-1] != 1:
            raise ValueError("Expected encoder and decoder widths with scalar output")
        self.fc_in = nn.ModuleList(nn.Linear(a, b) for a, b in pairwise(enc_in))
        self.encode_z = n_Z == n_X
        self.linear_mixed_effects = LinearMixedEffects_fast(
            enc_in[-1], enc_in[-1] if self.encode_z else n_Z, n_group, n_y=enc_out[0]
        )
        self.fc_out = nn.ModuleList(nn.Linear(a, b) for a, b in pairwise(enc_out))

    def _encode(self, x):
        for layer in self.fc_in:
            x = torch.tanh(layer(x))
        return x

    def forward(self, x, z, idx):
        h = self.linear_mixed_effects(self._encode(x), self._encode(z) if self.encode_z else z, idx)
        for layer in self.fc_out[:-1]:
            h = torch.tanh(layer(h))
        return self.fc_out[-1](h)


class MatrixFactorization(nn.Module):
    """Sparse user and item embeddings with a dot-product score."""

    def __init__(self, n_users, n_items, n_factors=20):
        super().__init__()
        self.user_factors = nn.Embedding(n_users, n_factors, sparse=True)
        self.item_factors = nn.Embedding(n_items, n_factors, sparse=True)

    def forward(self, user, item):
        return (self.user_factors(user) * self.item_factors(item)).sum(1)


class BiasedMatrixFactorization(MatrixFactorization):
    """Dot products with a separate user and item bias."""

    def __init__(self, n_users, n_items, n_factors=20):
        super().__init__(n_users, n_items, n_factors)
        self.user_biases = nn.Embedding(n_users, 1, sparse=True)
        self.item_biases = nn.Embedding(n_items, 1, sparse=True)
        for p in self.parameters():
            nn.init.normal_(p, std=1e-8)

    def forward(self, user, item):
        biases = self.user_biases(user) + self.item_biases(item)
        return super().forward(user, item) + biases.squeeze(1)
