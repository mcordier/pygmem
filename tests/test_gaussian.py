import torch

from pygmem._gaussian import conditional, cross, profile


def test_profile_matches_dense_gaussian():
    rng = torch.Generator().manual_seed(7)
    a = torch.randn(7, 3, generator=rng, dtype=torch.double)
    z = torch.randn(7, 2, generator=rng, dtype=torch.double)
    ids = torch.tensor([1, 0, 1, 0, 0, 1, 0])
    root = torch.tensor([[1.0, 0.0], [-0.2, 0.5]], dtype=torch.double)
    zz, za = cross(z, z, ids, 2), cross(z, a, ids, 2)

    def objective(r):
        return profile(a.T @ a, za, zz, r, len(z))[0]

    assert torch.autograd.gradcheck(objective, root.requires_grad_())
    loss, beta, variance = profile(a.T @ a, za, zz, root, len(z))
    v = torch.eye(len(z)) + (z @ root @ root.T @ z.T) * (ids[:, None] == ids)
    dist = torch.distributions.MultivariateNormal(a[:, :-1] @ beta, variance * v)
    torch.testing.assert_close(loss, -dist.log_prob(a[:, -1]))


def test_intercept_shrinks_small_groups_more():
    counts = torch.tensor([1.0, 9.0])
    effects = conditional(counts[:, None, None], counts[:, None], torch.ones(1, 1))
    torch.testing.assert_close(effects[:, 0], torch.tensor([0.5, 0.9]))
