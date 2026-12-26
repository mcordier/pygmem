"""Numerical references for the opt-in mean-field estimator."""

import math

import pytest
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

from pygmem import Bernoulli, Gaussian, NeuralMixedModel, NormalPrior, Poisson, RandomEffect


def intercept(scale="learned", noise="learned"):
    return NeuralMixedModel(
        nn.Identity(),
        [RandomEffect("id", scale=scale)],
        nn.Identity(),
        family=Gaussian(scale=noise),
        estimation="variational",
    ).double()


@pytest.mark.parametrize("strategy", ["joint", "alternating"])
def test_balanced_gaussian_recovers_ml_and_conditional_laws(strategy):
    # Two independent mean coordinates and four within-group contrasts.
    x = torch.zeros(6, 1, dtype=torch.double)
    y = torch.tensor([0.9, 1, 1.1, -0.9, -1, -1.1], dtype=torch.double)
    groups = {"id": ["a"] * 3 + ["b"] * 3}
    model = intercept().fit(x, y, groups, strategy=strategy, lr=0.03, epochs=500)
    sigma2 = 0.04 / 4
    tau2 = 1 - sigma2 / 3
    var = 1 / (1 / tau2 + 3 / sigma2)
    assert model.observation.scale.square().item() == pytest.approx(sigma2, abs=1e-5)
    assert model.prior("id").variance.item() == pytest.approx(tau2, abs=1e-4)
    for name, sign in [("a", 1), ("b", -1)]:
        q = model.posterior("id", name)
        assert q.mean.item() == pytest.approx(sign * var * 3 / sigma2, abs=1e-4)
        assert q.variance.item() == pytest.approx(var, abs=1e-5)


def test_gaussian_elbo_and_gradients_match_direct_calculation():
    model = intercept()
    x = torch.tensor([[2.0], [1.0], [2.5]], dtype=torch.double)
    y = torch.tensor([0.1, 1.8, 2.4], dtype=torch.double)
    groups = {"id": [0, 0, 1]}
    model.fit(x, y, groups, epochs=4, lr=0.1)
    loss = model._negative_elbo(x, y, model._codes(groups, x), 1)
    sigma = model.observation.scale
    prior = model.prior("id")
    expected = x.new_zeros(())
    for i, rows in [(0, slice(0, 2)), (1, slice(2, 3))]:
        q = model.posterior("id", i)
        expected = expected + kl_divergence(q, prior).sum()
        # Two symmetric samples integrate a quadratic exactly.
        for b in (q.mean - q.stddev, q.mean + q.stddev):
            expected = expected - 0.5 * Normal(x[rows, 0] + b, sigma).log_prob(y[rows]).sum()
    torch.testing.assert_close(loss, expected)
    actual_grad = torch.autograd.grad(loss, tuple(model.parameters()))
    expected_grad = torch.autograd.grad(expected, tuple(model.parameters()))
    for actual, ref in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, ref)


def crossed(family):
    return NeuralMixedModel(
        nn.Sequential(nn.Linear(2, 3), nn.Tanh()),
        [
            RandomEffect("site", scale=0.5),
            RandomEffect("id", kind="affine", prior=NormalPrior("diagonal")),
        ],
        nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 1)),
        projection=nn.Linear(3, 2),
        family=family,
        estimation="variational",
    )


@pytest.mark.parametrize("family", ["gaussian", Bernoulli(), Poisson()])
def test_nonlinear_crossed_effects_and_weights_only_checkpoint(family, tmp_path):
    torch.manual_seed(65)
    model = crossed(family)
    x, y = torch.randn(6, 2), torch.tensor([1, 0] * 3)
    groups = {"id": [0, 0, 1, 1, 2, 2], "site": ["north", "south"] * 3}
    model.fit(x, y, groups, epochs=5, n_samples=3, strategy="alternating")
    assert model.prior("site").stddev.tolist() == [0.5, 0.5]
    assert model.prior("id").stddev.shape == (2, 4)
    assert model.prior("id").stddev.std() > 0
    assert model.posterior("id", 1).mean.shape == (2, 4)
    with pytest.raises(KeyError):
        model.posterior("id", 100)
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    copy = crossed(family)
    copy.load_state_dict(torch.load(path, weights_only=True))
    for k in ("mean", "variance"):
        torch.testing.assert_close(
            getattr(model.posterior("id", 1), k), getattr(copy.posterior("id", 1), k)
        )
    torch.testing.assert_close(model.prior("id").variance, copy.prior("id").variance)
    torch.testing.assert_close(model.predict(x, groups), copy.predict(x, groups))
    new = {"id": [9], "site": ["other"]}
    torch.testing.assert_close(copy.predict(x[:1], new), copy.predict(x[:1]))


def test_free_point_model_uses_only_custom_loss():
    model = NeuralMixedModel(
        nn.Identity(), [RandomEffect("id", scale=None)], nn.Identity(), criterion=nn.HuberLoss()
    )
    x, y = torch.zeros(3, 1), torch.tensor([0.0, 1.0, 20.0])
    groups = {"id": [0, 0, 1]}
    before = torch.random.get_rng_state()
    model.fit(x, y, groups, epochs=2)
    scores = model(x, groups)
    torch.testing.assert_close(model.loss(scores, y), nn.HuberLoss(reduction="sum")(scores, y))
    assert list(model.parameters()) == [model.coefficients[0]]
    assert torch.equal(before, torch.random.get_rng_state())
    with pytest.raises(RuntimeError, match="variational"):
        model.prior("id")


def test_reject_ambiguous_scales_and_incompatible_objectives():
    with pytest.raises(ValueError, match="either"):
        RandomEffect("id", scale=1, prior=NormalPrior())
    for bad in [0, -0.1, math.inf, math.nan]:
        with pytest.raises(ValueError, match="scale"):
            Gaussian(bad)
    with pytest.raises(ValueError, match="scale"):
        intercept(None)
    with pytest.raises(ValueError, match="variational"):
        NeuralMixedModel(nn.Identity(), [RandomEffect("id", scale="learned")], nn.Identity())
    with pytest.raises(ValueError, match="criterion"):
        NeuralMixedModel(
            nn.Identity(),
            [RandomEffect("id")],
            nn.Identity(),
            criterion=nn.L1Loss(),
            estimation="variational",
        )
    model = intercept()
    with pytest.raises(ValueError, match="n_samples"):
        model.fit(torch.ones(1, 1), torch.ones(1), {"id": [1]}, n_samples=0)
