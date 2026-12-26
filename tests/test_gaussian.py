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


def test_panel_likelihood_and_forecast():
    import math

    from pygmem import GaussianPanel

    panel = GaussianPanel(1).double()
    with torch.no_grad():
        panel.log_noise.zero_()
        panel.raw.fill_(1)
    z = torch.ones(3, 1, dtype=torch.double)
    mean = torch.zeros(2, 3, dtype=torch.double)
    y = torch.tensor([[2.0, 4.0, 7.0], [1.0, -1.0, 0.0]], dtype=torch.double)
    dist = torch.distributions.MultivariateNormal(mean, torch.eye(3, dtype=torch.double) + 1)
    torch.testing.assert_close(panel(y, z), -dist.log_prob(y).mean() - 1.5 * math.log(2 * math.pi))
    torch.testing.assert_close(panel.forecast(mean, y[:, :2], z), y[:, :2].sum(1, keepdim=True) / 3)
    torch.testing.assert_close(panel.forecast(mean, y[:, :0], z), mean)


def test_panel_covariance_has_a_learning_signal_at_initialization():
    from pygmem import GaussianPanel

    panel = GaussianPanel(1)
    panel(torch.zeros(2, 3), torch.ones(3, 1)).backward()
    assert panel.raw.grad.abs().sum() > 0
