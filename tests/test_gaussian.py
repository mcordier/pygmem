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


def test_long_float_panel_matches_dense_double_precision():
    from pygmem import GaussianPanel

    panel = GaussianPanel(2)
    z = torch.stack((torch.ones(150), torch.arange(150)), dim=1).requires_grad_()
    y = torch.stack((z[:, 1].sin(), z[:, 1].cos())).detach()
    loss = panel(y, z)
    pred = panel.forecast(torch.zeros_like(y), y[:, :70], z)
    loss.backward()
    for tensor in (z, *panel.parameters()):
        assert torch.isfinite(tensor.grad).all()

    v = GaussianPanel(2).double().covariance(z.detach().double())
    quadratic = (y.double() * torch.linalg.solve(v, y.double().T).T).sum() / len(y)
    expected = y[:, :70].double() @ torch.linalg.solve(v[:70, :70], v[:70, 70:])
    torch.testing.assert_close(loss, (0.5 * (v.logdet() + quadratic)).float())
    torch.testing.assert_close(pred, expected.float())


def test_empty_panel_and_invalid_design():
    import pytest

    from pygmem import GaussianPanel

    panel = GaussianPanel(1)
    with pytest.raises(ValueError, match="group"):
        panel(torch.empty(0, 3), torch.ones(3, 1))
    with pytest.raises(ValueError, match="design"):
        panel.forecast(torch.zeros(2, 3), torch.empty(2, 0), torch.ones(3, 2))
    independent = GaussianPanel(0)
    assert torch.isfinite(independent(torch.ones(2, 3), torch.empty(3, 0)))


def test_panel_keeps_fractional_results_for_integer_observations():
    from pygmem import GaussianPanel

    panel = GaussianPanel(1)
    z = torch.ones(3, 1)
    observations = torch.tensor([[1, 2, 3]])
    loss = panel(observations, z)
    torch.testing.assert_close(loss, panel(observations.float(), z))
    loss.backward()
    assert panel.log_noise.grad is not None
    history = observations[:, :1] + 1
    torch.testing.assert_close(
        panel.forecast(observations, history, z),
        panel.forecast(observations.float(), history.float(), z),
    )
