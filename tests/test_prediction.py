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
