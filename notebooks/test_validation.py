"""Regression tests for the experiment protocol, independent of notebook outputs."""

import numpy as np
import pandas as pd
import pytest
from validation import MODELS, TASKS, evaluate_fold, recovery, scores, splits, study


@pytest.mark.parametrize(
    ("name", "subjects", "future"),
    [("Synthetic", 120, 8), ("Theophylline", 12, 4), ("RatWeight", 158, 6)],
)
def test_subject_splits_and_common_horizon(name, subjects, future):
    case = study(name)
    held_out = []
    for donors, held in splits(case):
        assert set(donors.id).isdisjoint(held.id)
        assert (held[held.visit > case.prefix].groupby("id").size() == future).all()
        held_out.extend(held.id.unique())
    assert len(held_out) == len(set(held_out)) == subjects


def test_response_visibility_and_no_double_conditioning():
    case = study("Theophylline")
    train, test = next(splits(case))

    def predict(frame):
        curves, _ = evaluate_fold(case, train, frame, 11, epochs=3, adapt_epochs=3)
        return curves.set_index(["task", "model", "id", "visit"]).pred.sort_index()

    original = predict(test)
    for count, tasks in [(0, ["Unseen"]), (3, ["Unseen", "First 3"]), (case.prefix, TASKS)]:
        changed = predict(test.assign(y=test.y + 1000 * (test.visit > count)))
        np.testing.assert_allclose(changed.loc[list(tasks)], original.loc[list(tasks)], atol=1e-6)
    for task in TASKS:
        residual = original.loc[task, "MLP + residual"] - original.loc[task, "MLP"]
        if task == "Unseen":
            np.testing.assert_allclose(residual, 0)
        else:
            last = 3 if task == "First 3" else case.prefix
            target = test[test.visit == last].set_index("id").y
            pred = original.loc[task, "MLP + residual"].xs(last, level="visit")
            np.testing.assert_allclose(pred, target, atol=1e-6)


def test_pooled_loss_and_subject_bootstrap():
    rows = pd.MultiIndex.from_product(
        [TASKS, MODELS, [11, 29], [0, 1], [False, True]],
        names=["task", "model", "seed", "id", "future"],
    ).to_frame(index=False)
    rows["y"] = 0.0
    rows["pred"] = np.where(rows.future, (rows.id + 1) * (rows.seed == 11), 999)
    rows.loc[rows.model == "MLP + residual", "pred"] = 0.0
    result = scores(rows, draws=500).loc["Known", "Slope"]
    # Equally likely errors 0, 0, 1 and 2. Bootstrap extremes repeat one subject twice.
    assert result.RMSE == pytest.approx(np.sqrt(1.25))
    assert result.MAE == pytest.approx(0.75)
    assert result.Low == pytest.approx(np.sqrt(0.5))
    assert result.High == pytest.approx(np.sqrt(2))


def test_recovery_inverts_the_noiseless_generator():
    case = study("Synthetic")
    oracle = case.frame.assign(model="oracle", task="Known", seed=1, pred=case.frame.signal)
    effects = recovery(case, oracle)
    for key in ("shift", "slope"):
        np.testing.assert_allclose(effects[key], effects["estimated_" + key], atol=1e-12)
