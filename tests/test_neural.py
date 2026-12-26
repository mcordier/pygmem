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
