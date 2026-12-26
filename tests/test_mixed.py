import numpy as np
import pandas as pd
import pytest
from statsmodels.regression.mixed_linear_model import MixedLM

from pygmem import MixedModel


@pytest.fixture
def sample():
    rng = np.random.default_rng(42)
    group = np.repeat(np.arange(36), rng.integers(4, 12, size=36))
    x = rng.normal(size=len(group))
    b, slope = rng.multivariate_normal([0, 0], [[1, 0.2], [0.2, 0.5]], size=36).T
    y = 2 + b[group] + (3 + slope[group]) * x + rng.normal(0, 0.35, len(x))
    return pd.DataFrame({"x": x, "y": y, "id": [f"g{i}" for i in group]}).sample(
        frac=1, random_state=3
    )


@pytest.mark.parametrize("effects", ["1", "1 + x"])
def test_matches_statsmodels(sample, effects):
    ref = MixedLM.from_formula("y ~ x", sample, groups="id", re_formula=effects).fit(reml=False)
    assert ref.converged
    model = MixedModel(f"y ~ x + ({effects} | id)").fit(sample)
    np.testing.assert_allclose(model.coef_, ref.fe_params, atol=1e-4)
    np.testing.assert_allclose(model.covariance_, ref.cov_re, atol=3e-4)
    assert model.residual_variance_ == pytest.approx(ref.scale, abs=1e-4)
    assert model.log_likelihood_ == pytest.approx(ref.llf, abs=1e-5)
    np.testing.assert_allclose(model.predict(sample), ref.fittedvalues, atol=1e-4)


def test_adaptation_without_refitting(sample):
    model = MixedModel("y ~ x + (1 | id)").fit(sample)
    new = pd.DataFrame({"x": [0.0, 0.0], "id": ["new", "other"]})
    before = model.predict(new)
    np.testing.assert_allclose(before, model.predict(new, population=True))
    history = new.iloc[:1].assign(y=before[0] + 1)
    weight = model.covariance_[0, 0] / (model.covariance_[0, 0] + model.residual_variance_)
    np.testing.assert_allclose(model.predict(new, history=history), before + [weight, 0.0])
    np.testing.assert_array_equal(model.predict(new), before)


def test_invalid_inputs(sample):
    with pytest.raises(ValueError, match="formula"):
        MixedModel("y ~ x")
    model = MixedModel("y ~ x + (1 | id)")
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(sample)
    with pytest.raises(ValueError, match="Missing"):
        model.fit(sample.assign(id=None))
    with pytest.raises(ValueError, match="rank"):
        model.fit(sample.assign(x=1))
