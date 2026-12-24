"""Regression cases for pygmem's single grouping factor."""
import contextlib
import io
import unittest

import numpy as np
import pandas as pd
import torch

from pygmem.gmem import GMEM


class TestPrediction(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.n = 203
        self.x = np.arange(self.n, dtype=np.float32)
        self.g = (np.arange(self.n) % 2).reshape(1, -1)
        self.df = pd.DataFrame({'a': self.x, 'b': np.ones(self.n), 'y_f': 777})
        self.m = GMEM()
        self.m.model = self.m.build_model(['a'], [['b']], self.g)
        with torch.no_grad():
            self.m.model.linear_f.linear.weight.fill_(2)
            self.m.model.linear_f.linear.bias.fill_(1)
            self.m.model.linear_r.embeddings1.weight.zero_()
            self.m.model.linear_r.embeddings2.weight.zero_()
            self.m.model.linear_r.embeddings2.weight[1].fill_(4)
        self.expected = 2 * self.x + 1 + 4 * self.g[0]

    def predict(self):
        return self.m.predict(self.df, ['a'], [['b']], self.g)

    def test_position_and_shape_across_batches(self):
        first = self.predict()
        self.assertEqual(first.shape, (self.n,))
        np.testing.assert_array_equal(first, self.expected)
        np.testing.assert_array_equal(first, self.predict())

    def test_dataframe_and_training_mode(self):
        original = self.df.copy(deep=True)
        self.m.model.train()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.predict()
        self.assertTrue(self.m.model.training)
        pd.testing.assert_frame_equal(original, self.df)
        self.assertEqual(out.getvalue(), '')

    def test_numpy_input(self):
        v = self.df[['a', 'b']].to_numpy()
        original = v.copy()
        np.testing.assert_array_equal(self.m.predict(v, [0], [[1]], self.g), self.expected)
        np.testing.assert_array_equal(v, original)

    def test_group_count(self):
        self.assertEqual(self.m.n_groups, 2)

    def test_training_smoke(self):
        data = self.df.assign(target=self.expected)
        self.m.fit(data, ['a'], [['b']], self.g, 'target', epochs=1, save_model=False)
        self.assertTrue(np.isfinite(self.predict()).all())

    def test_unfitted(self):
        with self.assertRaises(RuntimeError):
            GMEM().predict(self.df, ['a'], [['b']], self.g)

    def test_unknown_group(self):
        with self.assertRaises(ValueError):
            self.m.predict(self.df, ['a'], [['b']], np.full_like(self.g, 2))

    def test_non_contiguous_training_ids_rejected(self):
        with self.assertRaises(ValueError):
            GMEM().build_model(['a'], [['b']], self.g + 1)

    def test_logistic_inverse_link(self):
        from pygmem.gmem import LogitLinearMixedEffectModel
        model = LogitLinearMixedEffectModel(max_iterations=3)
        scores = torch.tensor([-2., 0., 2.])
        torch.testing.assert_close(model.theta(scores), torch.sigmoid(scores))
        self.assertEqual(model.max_iterations, 3)

    def test_silent_prediction_on_empty_data(self):
        result = self.m.predict(self.df.iloc[:0], ['a'], [['b']], self.g[:, :0])
        self.assertEqual(result.shape, (0,))
