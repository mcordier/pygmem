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


@pytest.mark.parametrize(("offset", "amplitude"), [(0, 1.3), (1e8, 3), (0, 0.4)])
def test_balanced_pairs_match_closed_form_ml(offset, amplitude):
    # Within-pair deviations are +/-1. Between-pair means are offset +/- amplitude.
    means = np.repeat(np.tile([-amplitude, amplitude], 20), 2)
    y = offset + means + np.tile([-1, 1], 40)
    data = pd.DataFrame({"id": np.arange(80) // 2, "y": y})
    model = MixedModel("y ~ 1 + (1 | id)").fit(data)
    expected = max(0, amplitude**2 - 1)
    assert model.covariance_[0, 0] == pytest.approx(expected, abs=1e-6)
    assert model.residual_variance_ == pytest.approx(min(2, 1 + amplitude**2))
    np.testing.assert_allclose(
        model.predict(data) - offset, means * expected / (1 + expected), atol=1e-6
    )
    np.testing.assert_allclose(
        model.predict(pd.DataFrame(index=[1, 2]), population=True), [offset] * 2, atol=1e-8
    )


def test_degenerate_designs(sample):
    with pytest.raises(ValueError, match="random"):
        MixedModel("y ~ 1 + (0 + z | id)").fit(sample.assign(z=0))
    with pytest.raises(ValueError, match="residual"):
        MixedModel("y ~ x + (1 | id)").fit(sample.assign(y=1 + 3 * sample.x))


@pytest.mark.parametrize("scale", [1e-5, 1e5])
def test_slope_units_preserve_predictions_and_history(sample, scale):
    reference = MixedModel("y ~ x + (1 + x | id)").fit(sample)
    changed = sample.assign(x=sample.x * scale)
    model = MixedModel("y ~ x + (1 + x | id)").fit(changed)
    np.testing.assert_allclose(model.coef_ * [1, scale], reference.coef_, atol=1e-6)
    units = np.diag([1, scale])
    np.testing.assert_allclose(units @ model.covariance_ @ units, reference.covariance_, atol=1e-6)
    np.testing.assert_allclose(model.random_effects_ @ units, reference.random_effects_, atol=1e-6)
    np.testing.assert_allclose(model.predict(changed), reference.predict(sample), atol=1e-6)
    test = sample.head(2).assign(id="new")
    new = changed.head(2).assign(id="new")
    np.testing.assert_allclose(
        model.predict(new, history=new.head(1)),
        reference.predict(test, history=test.head(1)),
        atol=1e-6,
    )


def test_full_rank_columns_can_still_alias_variances():
    # Two distinct design rows for three unknown entries in the covariance.
    data = pd.DataFrame(
        {"id": np.arange(80) // 4, "x": np.arange(80) // 4 % 2, "y": np.arange(80) % 7}
    )
    with pytest.raises(ValueError, match="identifiable"):
        MixedModel("y ~ x + (1 + x | id)").fit(data)
    # A third distinct row makes the three quadratic coefficients identifiable.
    MixedModel("y ~ x + (1 + x | id)").fit(data.assign(x=data.id % 3))


def test_gaussian_line_search_recovery(monkeypatch, sample):
    from scipy.optimize import OptimizeResult, minimize

    from pygmem import _gaussian

    # Reproduce an intermittent SciPy line-search exit without relying on CPU rounding.
    def stop_line_search(fun, x0, **kwargs):
        if kwargs["method"] == "L-BFGS-B":
            return OptimizeResult(x=x0, success=False, message="ABNORMAL_TERMINATION_IN_LNSRCH")
        return minimize(fun, x0, **kwargs)

    monkeypatch.setattr(_gaussian, "minimize", stop_line_search)
    fit = MixedModel("y ~ x + (1 + x | id)").fit(sample)
    reference = MixedLM.from_formula("y ~ x", sample, groups="id", re_formula="1 + x").fit(
        reml=False
    )
    assert fit.log_likelihood_ == pytest.approx(reference.llf, abs=1e-5)
    np.testing.assert_allclose(fit.predict(sample), reference.fittedvalues, atol=1e-4)
