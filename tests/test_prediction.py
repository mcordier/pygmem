"""Regression cases adapted from mcordier/pygmem#2 for the original GMEM API."""

import numpy as np
import pandas as pd
import pytest
import torch

from pygmem.gmem import GMEM


@pytest.mark.parametrize("as_array", [True, False])
def test_predict_preserves_rows_inputs_and_mode(as_array):
    model = GMEM(1, 1, 2)
    x = np.arange(203, dtype=np.float32)[::-1].copy()
    groups = np.arange(len(x)) % 2
    frame = pd.DataFrame({"x": x, "y": 777})
    data = frame.to_numpy() if as_array else frame
    cols = [0] if as_array else ["x"]
    with torch.no_grad():
        model.model.linear_f.linear.weight.fill_(2)
        model.model.linear_f.linear.bias.fill_(1)
        for i, layer in enumerate(model.model.linears.values()):
            layer.weight.zero_()
            layer.bias.fill_(4 * i)
    original = data.copy()
    for training in (True, False):
        model.model.train(training)
        pred = model.predict(data, cols, cols, groups)
        np.testing.assert_array_equal(pred, 2 * x + 1 + 4 * groups)
        np.testing.assert_array_equal(data, original)
        assert model.model.training == training


def test_empty_and_invalid_groups():
    model = GMEM(1, 1, 2)
    frame = pd.DataFrame({"x": [1.0, 2.0]})
    assert model.predict(frame.iloc[:0], ["x"], ["x"], []).shape == (0,)
    for ids in ([0], [0, -1], [1, 2], [0.1, 1.0]):
        with pytest.raises(ValueError, match="group"):
            model.predict(frame, ["x"], ["x"], ids)


def test_fit_and_predict():
    torch.manual_seed(3)
    model = GMEM(1, 1, 2)
    data = np.arange(16).reshape(8, 2)
    groups = np.arange(8) % 2
    before = model.predict(data, [0], [0], groups)
    model.fit(data, [0], [0], groups, 1, epochs=2, save_model=False)
    after = model.predict(data, [0], [0], groups)
    assert np.isfinite(after).all() and not np.allclose(before, after)


def test_neural_checkpoint_round_trip(tmp_path):
    def make():
        return GMEM(1, 1, 2, enc_in=[1, 4], enc_out=[4, 5, 3, 1])

    data = np.arange(16).reshape(8, 2)
    args = data, [0], [0], np.arange(8) % 2
    model = make().fit(*args, 1, epochs=2, save_model=False)
    model.save(tmp_path)
    restored = make()
    restored.load(tmp_path)
    np.testing.assert_array_equal(model.predict(*args), restored.predict(*args))
    state = {k: v for k, v in model.model.state_dict().items() if not k.startswith("fc")}
    torch.save(state, model.get_model_path(tmp_path))
    with pytest.raises(RuntimeError, match="fc_in"):
        restored.load(tmp_path)


def test_custom_loss_drives_updates():
    model = GMEM(1, 1, 2, criterion=lambda pred, y: (pred * 0).sum())
    args = np.arange(16).reshape(8, 2), [0], [0], np.arange(8) % 2
    before = model.predict(*args)
    model.fit(*args, 1, epochs=2, save_model=False)
    np.testing.assert_array_equal(before, model.predict(*args))


def test_mixed_batch_routes_gradients_by_row():
    model = GMEM(1, 1, 2).model
    x = torch.tensor([[2.0], [3.0], [5.0]])
    model(x, x, torch.tensor([1, 0, 1])).sum().backward()
    assert model.linears["0"].weight.grad.item() == 3
    assert model.linears["1"].weight.grad.item() == 7


@pytest.mark.parametrize("n_z", [1, 2])
def test_neural_uses_z_and_distinct_fixed_outputs(n_z):
    model = GMEM(1, n_z, 2, enc_in=(1, 3), enc_out=(4, 1))
    net = model.model
    assert net.linear_f.linear.weight.shape == (4, 3)
    assert not any(k.startswith("linears.") for k in net.state_dict())
    with torch.no_grad():
        for param in net.parameters():
            param.fill_(1)
    args = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]), [0], list(range(1, n_z + 1)), [0, 0]
    a, b = model.predict(*args)
    assert b > a


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_double_precision_model_data_and_training(device):
    model = GMEM(1, 1, 2, family="poisson")
    model.model.to(device=device, dtype=torch.double)
    args = np.array([[0, 1], [1, 2], [0, 2], [1, 3]]), [0], [0], [0, 0, 1, 1]
    model.fit(*args, 1, epochs=2, strategy="alternating", save_model=False)
    pred = model.predict(*args)
    assert pred.dtype == np.float64 and (pred > 0).all()
    with pytest.raises(ValueError, match="one target"):
        model.fit(*args, [0, 1], epochs=1, save_model=False)


def test_legacy_named_family_matches_link_and_checks_targets():
    model = GMEM(1, 1, 2, family="bernoulli")
    other = GMEM(1, 1, 2, theta=torch.sigmoid)
    other.model.load_state_dict(model.model.state_dict())
    args = np.array([[0, 1], [1, 2]]), [0], [0], [0, 1]
    np.testing.assert_array_equal(model.predict(*args), other.predict(*args))
    with pytest.raises(ValueError, match="binary"):
        model.fit(*args, 1, epochs=1, save_model=False)


def test_load_early_shared_scalar_checkpoint(tmp_path):
    model = GMEM(1, 1, 1, enc_in=(1, 3), enc_out=(2, 1))
    state = model.model.state_dict()
    for key, tensor in list(state.items()):
        if key.startswith("linear_mixed_effects.linear_f."):
            state[key] = tensor[:1]
        if key.startswith("linear_mixed_effects."):
            state[key.removeprefix("linear_mixed_effects.")] = state[key]
    torch.save(state, model.get_model_path(tmp_path))
    model.load(tmp_path)
    for param in model.model.linear_f.parameters():
        torch.testing.assert_close(param[0], param[1])


def test_invalid_training_options_preserve_legacy_weights():
    model = GMEM(1, 1, 2)
    args = np.arange(8).reshape(4, 2), [0], [0], [0, 0, 1, 1]
    before = model.predict(*args)
    with pytest.raises(ValueError, match="epochs"):
        model.fit(*args, 1, epochs=0, reset_weights=True, save_model=False)
    np.testing.assert_array_equal(model.predict(*args), before)
