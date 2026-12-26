import pytest
import torch
from torch import nn

from pygmem import MixedLinear, NeuralMixedModel, RandomEffect


@pytest.mark.parametrize("kind", ["intercept", "slope", "affine"])
def test_mixed_linear_matches_per_row_reference_and_gradients(kind):
    layer = MixedLinear(3, 2, 2, kind=kind).double()
    x = torch.randn(4, 3, dtype=torch.double, requires_grad=True)
    ids = torch.tensor([1, 0, -1, 1])
    with torch.no_grad():
        layer.coefficients.normal_()
    expected = []
    for row, i in zip(x, ids, strict=True):
        result = layer.weight @ row + layer.bias
        if i >= 0:
            w = layer.coefficients[i]
            if kind == "intercept":
                result = result + w
            else:
                result = result + w[:, :3] @ row
                if kind == "affine":
                    result = result + w[:, 3]
        expected.append(result)
    actual = layer(x, ids)
    torch.testing.assert_close(actual, torch.stack(expected))
    params = (x, *layer.parameters())
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), params),
        torch.autograd.grad(torch.stack(expected).sum(), params),
    )


def test_crossed_matrices_use_original_features_and_restore():
    def model():
        return NeuralMixedModel(
            nn.Identity(),
            [RandomEffect("a", kind="affine"), RandomEffect("b", kind="slope")],
            nn.Identity(),
            projection=nn.Linear(2, 1),
        )

    x = torch.tensor([[2.0, 3.0], [2.0, 3.0], [2.0, 3.0]])
    fitted = model().fit(x, torch.zeros(3), {"a": ["x"] * 3, "b": [0] * 3}, epochs=1)
    with torch.no_grad():
        fitted.projection.weight.fill_(1)
        fitted.projection.bias.zero_()
        fitted.coefficients[0][0, 0] = torch.tensor([2.0, 3.0, 1.0])
        fitted.coefficients[1][0, 0] = torch.tensor([1.0, -1.0])
    groups = {"a": ["x", "x", "new"], "b": [0, 1, 1]}
    copy = model()
    copy.load_state_dict(fitted.state_dict())
    for net in (fitted, copy):
        torch.testing.assert_close(net.predict(x, groups), torch.tensor([18.0, 19.0, 5.0]))


def test_additive_checkpoint_upgrade():
    net = NeuralMixedModel(nn.Identity(), [RandomEffect("g", 1)], nn.Identity())
    state = {
        "shifts.0": torch.tensor([[3.0]]),
        "_extra_state": {"family": "gaussian", "effects": [("g", 1, 1.0)], "labels": {"g": ["a"]}},
    }
    net.load_state_dict(state)
    torch.testing.assert_close(net.predict(torch.ones(1, 1), {"g": ["a"]}), torch.tensor([4.0]))


def test_regularization_anchors_decoder_scale_and_can_be_disabled():
    x, y = torch.zeros(3, 1), torch.ones(3)
    for scale in (None, 1.0):
        model = NeuralMixedModel(
            nn.Identity(), [RandomEffect("g", scale=scale)], nn.Linear(1, 1, bias=False)
        )
        groups = {"g": [0] * 3}
        model.fit(x, y, groups, epochs=1)
        losses = []
        with torch.no_grad():
            for multiplier in (1, 100):
                model.decoder.weight.fill_(multiplier)
                model.coefficients[0].fill_(1 / multiplier)
                scores = model(x, groups)
                torch.testing.assert_close(scores, y)
                losses.append(model.loss(scores, y).item())
        if scale is None:
            assert losses == [0, 0]
        else:
            assert losses[1] > losses[0]


def test_prediction_preserves_frozen_submodules():
    encoder = nn.Sequential(nn.BatchNorm1d(1).eval(), nn.Dropout())
    net = NeuralMixedModel(encoder, [], nn.Identity())
    net.predict(torch.ones(3, 1))
    assert net.training and encoder[1].training and not encoder[0].training


def test_invalid_width_and_group_codes():
    with pytest.raises(ValueError, match="dimension"):
        NeuralMixedModel(nn.Identity(), [RandomEffect("g", 2)], nn.Identity()).fit(
            torch.ones(2, 1), torch.ones(2), {"g": [1, 2]}, epochs=1
        )
    with pytest.raises(ValueError, match="code"):
        MixedLinear(1, 1, 2)(torch.ones(2, 1), torch.tensor([1, -2]))


def test_opposing_slopes_generalize_to_held_out_inputs():
    t = torch.linspace(-1, 1, 81)
    x, y = t.repeat(2)[:, None], torch.cat([t, -t])
    ids = torch.arange(2).repeat_interleave(len(t))
    train = torch.arange(len(x)) % len(t) % 4 != 0
    torch.manual_seed(7)
    model = NeuralMixedModel(
        nn.Identity(), [RandomEffect("g", kind="slope")], nn.Identity(), projection=nn.Linear(1, 1)
    )
    model.fit(x[train], y[train], {"g": ids[train]}, epochs=400, lr=0.03)
    pred = model.predict(x[~train], {"g": ids[~train]})
    assert (pred - y[~train]).square().mean().sqrt() < 0.04
