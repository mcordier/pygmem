import pytest
import torch
from torch import nn

from pygmem import NeuralMixedModel, RandomEffect


def neural(family="gaussian"):
    return NeuralMixedModel(
        nn.Sequential(nn.Linear(1, 4), nn.Tanh()),
        [RandomEffect("subject", 4), RandomEffect("site", 4, scale=0.5)],
        nn.Linear(4, 1),
        family=family,
    )


@pytest.mark.parametrize("family", ["gaussian", "poisson", "bernoulli"])
def test_objective_gradient(family):
    model = NeuralMixedModel(nn.Identity(), [], nn.Identity(), family)
    scores = torch.tensor([-1.0, 0.0, 1.0], requires_grad=True)
    y = torch.tensor([0.0, 1.0, 1.0])
    expected = {"gaussian": scores, "poisson": scores.exp(), "bernoulli": scores.sigmoid()}[family]
    model.loss(scores, y).backward()
    torch.testing.assert_close(scores.grad, expected - y)
    torch.testing.assert_close(model.predict(scores), expected)


@pytest.mark.parametrize("family", ["gaussian", "poisson", "bernoulli"])
def test_fit_crossed_effects_and_restore(family, tmp_path):
    torch.manual_seed(7)
    x = torch.zeros(60, 1)
    groups = {"subject": ["a", "b"] * 30, "site": [2, 8, 40] * 20}
    y = torch.tensor([0.0, 1.0] * 30)
    model = neural(family).fit(x, y, groups, lr=0.04, epochs=80)
    pred = model.predict(x, groups)
    assert (pred[1::2] - pred[::2]).mean() > 0.5
    assert model.training
    unknown = {"subject": ["new"], "site": [100]}
    torch.testing.assert_close(model.predict(x[:1], unknown), model.predict(x[:1]))
    path = tmp_path / "weights.pt"
    torch.save(model.state_dict(), path)
    copy = neural(family)
    copy.load_state_dict(torch.load(path, weights_only=True))
    torch.testing.assert_close(copy.predict(x, groups), pred)
    with pytest.raises(ValueError, match="label"):
        model.predict(x, unknown)


def test_partial_pooling_penalty():
    model = NeuralMixedModel(nn.Identity(), [RandomEffect("g", 1, scale=2)], nn.Identity())
    x = torch.zeros(8, 1)
    ids = {"g": [1] + [4] * 7}
    model.fit(x, torch.ones(8), ids, epochs=300, lr=0.05)
    # Gaussian MAP equals the conditional mean for the identity decoder.
    torch.testing.assert_close(
        model.predict(x, ids)[[0, -1]], torch.tensor([1 / 1.25, 7 / 7.25]), atol=1e-4, rtol=0
    )


def test_invalid_target():
    with pytest.raises(ValueError, match="binary"):
        neural("bernoulli").fit(torch.ones(1, 1), torch.tensor([2]), {})


@pytest.mark.parametrize(("strategy", "shift"), [("joint", 0.25), ("alternating", 0.125)])
def test_alternating_recomputes_group_gradient(strategy, shift):
    projection = nn.Linear(1, 1, bias=False)
    nn.init.zeros_(projection.weight)
    model = NeuralMixedModel(
        nn.Identity(), [RandomEffect("g", scale=None)], nn.Identity(), projection=projection
    )
    model.fit(
        torch.ones(1, 1),
        torch.ones(1),
        {"g": [0]},
        strategy=strategy,
        lr=0.5,
        lr_effects=0.25,
        epochs=1,
        optimizer=torch.optim.SGD,
    )
    assert projection.weight.item() == 0.5
    assert model.coefficients[0].item() == shift


def test_custom_loss_uses_response_mean_and_separate_penalty():
    model = NeuralMixedModel(
        nn.Identity(), [RandomEffect("id")], nn.Identity(), family="poisson", criterion=nn.L1Loss()
    )
    model.fit(torch.zeros(2, 1), torch.ones(2), {"id": [1, 1]}, epochs=1)
    with torch.no_grad():
        model.coefficients[0].fill_(2)
    scores = torch.zeros(2, requires_grad=True)
    loss = model.loss(scores, torch.tensor([2.0, 3.0]))
    assert loss.item() == 5
    loss.backward()
    torch.testing.assert_close(scores.grad, -torch.ones(2))


def test_poisson_overflow_is_reported_including_final_step():
    model = NeuralMixedModel(nn.Identity(), [RandomEffect("id")], nn.Identity(), "poisson")
    with pytest.raises(FloatingPointError, match="prediction"):
        model.predict(torch.tensor([[89.0]]))
    with pytest.raises(FloatingPointError, match="prediction"):
        model.fit(torch.zeros(1, 1), torch.tensor([2.0]), {"id": [1]}, epochs=1, lr=100)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_fit_unknown_labels_and_checkpoint():
    model = neural().cuda()
    x = torch.zeros(6, 1, device="cuda")
    groups = {"subject": torch.arange(6, device="cuda"), "site": ["x"] * 6}
    model.fit(x, torch.ones(6, device="cuda"), groups, epochs=3, strategy="alternating")
    copy = neural()
    copy.load_state_dict(model.state_dict())
    torch.testing.assert_close(copy.predict(x.cpu(), groups), model.predict(x, groups).cpu())
    torch.testing.assert_close(
        model.predict(x[:1], {"subject": [7], "site": ["a"]}), model.predict(x[:1])
    )


@pytest.mark.parametrize(
    "kwargs", [{"epochs": 0}, {"block_size": 0}, {"strategy": "bad"}, {"lr_effects": -1}]
)
def test_invalid_training_options_preserve_fitted_effects(kwargs):
    model = NeuralMixedModel(nn.Identity(), [RandomEffect("g")], nn.Identity())
    x, y = torch.zeros(2, 1), torch.ones(2)
    groups = {"g": [1, 2]}
    model.fit(x, y, groups, epochs=1)
    before = model.predict(x, groups)
    with pytest.raises(ValueError):
        model.fit(x, y, {"g": [3, 4]}, **kwargs)
    torch.testing.assert_close(model.predict(x, groups), before)


def test_population_loss_before_fit():
    model = NeuralMixedModel(nn.Identity(), [RandomEffect("g")], nn.Identity())
    x = torch.tensor([[2.0], [3.0]], requires_grad=True)
    loss = model.loss(model(x), torch.ones(2))
    assert loss.item() == 2.5
    loss.backward()
    torch.testing.assert_close(x.grad, x.detach() - 1)
