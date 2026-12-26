"""Small, matched longitudinal experiments using the installed PyGmem estimators."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from pygmem import MixedModel, NeuralMixedModel, RandomEffect

DATA = Path(__file__).resolve().parents[1] / "examples" / "data"
SEEDS = (11, 29, 47)
TASKS = ("Unseen", "First 3", "Full prefix", "Known")
CLASSICAL = ("OLS", "Mixed ML")
EFFECTS = ("Intercept", "Slope", "Affine")
MODELS = (*CLASSICAL, "MLP", "MLP + residual", *EFFECTS)


@dataclass(frozen=True)
class Study:
    name: str
    frame: pd.DataFrame
    inputs: list[str]
    prefix: int
    folds: int
    time: str
    response: str


def study(name: str) -> Study:
    """Fixed transformations use only time and baseline covariates."""
    features = ["t", "t2", "t3"]
    if name == "Synthetic":
        rng = np.random.default_rng(2026)
        ids = np.repeat(np.arange(120), 24)
        time = np.tile(np.linspace(-1, 1, 24), 120)
        shift = rng.normal(0, 0.35, 120)[ids]
        slope = rng.normal(0, 0.6, 120)[ids]
        signal = (1 + slope) * np.tanh(2 * time) + shift
        df = pd.DataFrame(
            {"id": ids, "time": time, "t": time, "shift": shift, "slope": slope, "signal": signal}
        )
        df["y"] = signal + rng.normal(0, 0.1, len(ids))
        settings = 16, 5, "Time", "Response"
    elif name == "Theophylline":
        df = pd.read_csv(DATA / "theophyllineData.csv").rename(columns={"concentration": "y"})
        df["t"] = np.log(df.time) / 2
        df["mass"] = (df.weight - 70) / 20
        features.append("mass")
        settings = 6, 4, "Time (hours)", "Concentration"
    elif name == "RatWeight":
        df = pd.read_csv(DATA / "ratWeight.csv").rename(columns={"weight": "y", "week": "time"})
        df = df[df.groupby("id").time.transform("size") == 14].copy()
        df["t"] = (df.time - 7.5) / 6.5
        for key, level in (("gender", "Male"), ("regime", "GMO"), ("dosage", "33%")):
            df[key] = np.where(df[key] == level, 1.0, -1.0)
            features.append(key)
        df["sex_time"] = df.gender * df.t
        features.append("sex_time")
        settings = 8, 5, "Week", "Weight (g)"
    else:
        raise ValueError(name)
    df = df.sort_values(["id", "time"]).reset_index(drop=True)
    df["t2"], df["t3"] = df.t**2, df.t**3
    df["visit"] = df.groupby("id").cumcount() + 1
    assert not df.duplicated(["id", "time"]).any()
    assert df.groupby("id").size().nunique() == 1
    assert np.isfinite(df[[*features, "y"]]).all().all()
    return Study(name, df, features, *settings)


def splits(case: Study):
    """Hold out entire people or animals. Never split an individual's visits across folds."""
    df = case.frame
    ids = np.random.default_rng(51).permutation(df.id.unique())
    for test_ids in np.array_split(ids, case.folds):
        test = df.id.isin(test_ids)
        yield df[~test], df[test]


def network(width: int, model: str, seed: int) -> NeuralMixedModel:
    """Identical shared initialization for all four fitted neural models."""
    torch.manual_seed(seed)
    effects = [] if model == "MLP" else [RandomEffect("id", kind=model.lower(), scale=0.5)]
    return NeuralMixedModel(
        nn.Sequential(nn.Linear(width, 4), nn.Tanh()),
        effects,
        nn.Sequential(nn.Tanh(), nn.Linear(4, 1)),
        projection=nn.Linear(4, 4),
        shared_l2=0.01,
    )


def _neural_fit(net, data, inputs, epochs):
    x = torch.tensor(data[inputs].to_numpy(), dtype=torch.float32)
    y = torch.tensor(data.y.to_numpy(), dtype=torch.float32)
    return net.fit(x, y, {"id": data.id} if net.effects else {}, epochs=epochs, lr=0.03)


def _classical(train, grid, inputs, model):
    if model == "OLS":
        coef = np.linalg.lstsq(train[inputs].assign(bias=1), train.y, rcond=None)[0]
        return grid[inputs].assign(bias=1).to_numpy() @ coef
    return MixedModel("y ~ " + " + ".join(inputs) + " + (1 + t | id)").fit(train)


def _residual(grid, history, pred):
    """Add the last available residual for each subject to its shared forecast."""
    last = history.groupby("id").tail(1)
    residual = last.y - pd.Series(pred, index=grid.index).loc[last.index]
    return pred + grid.id.map(dict(zip(last.id, residual, strict=True))).to_numpy()


def evaluate_fold(case, donors, held, seed, *, epochs=240, adapt_epochs=80, classical=True):
    """Return original-unit curves for one fold. Scoring uses only the common future."""
    center, scale = donors.y.mean(), donors.y.std(ddof=0)
    train = donors.assign(y=(donors.y - center) / scale)
    prefix = held[held.visit <= case.prefix]
    prefix = prefix.assign(y=(prefix.y - center) / scale)
    first = prefix[prefix.visit <= 3]
    grid = held[["id", "time", "visit", *case.inputs]]
    x = torch.tensor(grid[case.inputs].to_numpy(), dtype=torch.float32)
    curves, times = [], []
    models = [*(CLASSICAL if classical else ()), "MLP", *EFFECTS]

    def record(task, model, pred, population):
        curves.append(
            held[["id", "time", "visit", "y"]].assign(
                task=task,
                model=model,
                seed=seed,
                pred=center + scale * pred,
                population=center + scale * population,
            )
        )

    for pooled in (False, True):
        sample = pd.concat([train, prefix]) if pooled else train
        scenarios = (
            {"Known": prefix}
            if pooled
            else {"Unseen": None, "First 3": first, "Full prefix": prefix}
        )
        for model in models:
            start = perf_counter()
            if model in CLASSICAL:
                fit = _classical(sample, grid, case.inputs, model)
            else:
                net = network(len(case.inputs), model, seed)
                fit = _neural_fit(net, sample, case.inputs, epochs)
            cost = perf_counter() - start
            if model == "OLS":
                population = fit
            elif model == "Mixed ML":
                population = fit.predict(grid, population=True)
            else:
                population = fit.predict(x).numpy()
            for task, history in scenarios.items():
                adapt = 0.0
                if model == "OLS":
                    pred = population
                elif model == "Mixed ML":
                    pred = fit.predict(grid, history=None if pooled else history)
                elif model == "MLP":
                    pred = population
                    corrected = pred if history is None else _residual(grid, history, pred)
                    record(task, "MLP + residual", corrected, population)
                else:
                    active = fit
                    if history is not None and not pooled:
                        # fit resets the label table. Only these new coefficients train.
                        start = perf_counter()
                        active = deepcopy(fit).requires_grad_(False).eval()
                        _neural_fit(active, history, case.inputs, adapt_epochs)
                        adapt = perf_counter() - start
                    pred = active.predict(x, {"id": grid.id}).numpy()
                times.append(
                    {"model": model, "task": task, "fit_s": cost, "adapt_s": adapt, "seed": seed}
                )
                record(task, model, pred, population)
    return pd.concat(curves, ignore_index=True), pd.DataFrame(times)


def run(case: Study, seeds=SEEDS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pair seeds and folds across models. Reuse deterministic classical estimates."""
    torch.set_num_threads(1)
    # Pay PyTorch’s lazy optimizer import cost outside the timing window.
    torch.optim.Adam([nn.Parameter(torch.zeros(1))])
    forecasts, timings = [], []
    for fold, (donors, held) in enumerate(splits(case)):
        for i, seed in enumerate(seeds):
            pred, times = evaluate_fold(case, donors, held, seed, classical=i == 0)
            if i == 0:
                reference = pred[pred.model.isin(CLASSICAL)]
            else:
                pred = pd.concat([pred, reference.assign(seed=seed)])
            forecasts.append(pred.assign(fold=fold))
            timings.append(times.assign(fold=fold))
    curves = pd.concat(forecasts, ignore_index=True)
    curves["future"] = curves.visit > case.prefix
    assert len(curves) == len(case.frame) * len(MODELS) * len(TASKS) * len(seeds)
    assert not curves.duplicated(["id", "visit", "seed", "model", "task"]).any()
    assert np.isfinite(curves[["pred", "population"]]).all().all()
    cold = curves[curves.task == "Unseen"]
    np.testing.assert_allclose(cold.pred, cold.population, atol=1e-5)
    return curves, pd.concat(timings, ignore_index=True)


def scores(curves: pd.DataFrame, draws: int = 2000) -> pd.DataFrame:
    """Pair errors by subject across every model, seed and prediction task.

    Pool losses before taking roots. Resample whole subjects with predictions
    held fixed. This measures test-cohort variation conditional on the fits.
    """
    test = curves[curves.future]
    error = test.pred - test.y
    loss = test.assign(square=error**2, absolute=error.abs())
    keys = ["task", "model"]
    by_id = loss.groupby(["id", *keys]).square.mean().unstack(keys)
    rmse = np.sqrt(by_id.mean())
    table = rmse.rename("RMSE").to_frame()
    table["MAE"] = loss.groupby(keys).absolute.mean()
    per_seed = np.sqrt(loss.groupby([*keys, "seed"]).square.mean())
    table["Seed SD"] = per_seed.groupby(keys).std()
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(len(by_id), np.full(len(by_id), 1 / len(by_id)), size=draws)
    samples = pd.DataFrame(np.sqrt(weights @ by_id.to_numpy() / len(by_id)), columns=by_id.columns)
    for task in TASKS:
        ref = (task, "MLP + residual")
        for model in MODELS:
            idx = (task, model)
            table.loc[idx, "Delta"] = rmse[idx] - rmse[ref]
            table.loc[idx, ["Low", "High"]] = np.quantile(
                samples[idx] - samples[ref], [0.025, 0.975]
            )
    return table.loc[pd.MultiIndex.from_product([TASKS, MODELS], names=keys)]


def recovery(case: Study, curves: pd.DataFrame) -> pd.DataFrame:
    """Project predicted synthetic curves onto the known basis 1 and tanh(2t).

    The entire predicted grid is used for this diagnostic. Only the terminal
    visits count for out-of-sample RMSE. No observed responses enter the projection.
    """
    basis = np.tanh(2 * curves.time)
    group = curves.assign(product=curves.pred * basis, energy=basis**2).groupby(
        ["task", "model", "seed", "id"]
    )
    estimates = group.pred.mean().rename("estimated_shift").to_frame()
    estimates["estimated_slope"] = group.product.sum() / group.energy.sum() - 1
    truth = case.frame.groupby("id")[["shift", "slope"]].first()
    return estimates.reset_index().join(truth, on="id")


def timing(times: pd.DataFrame) -> pd.DataFrame:
    """Median seconds per fold for training and per held-out batch for local updates."""
    fits = times.groupby(["model", "task"]).fit_s.median().unstack()
    local = times.groupby(["model", "task"]).adapt_s.median().unstack()
    result = fits[["Unseen", "Known"]].rename(columns={"Unseen": "Donors", "Known": "Pooled"})
    result["Adapt 3"] = local["First 3"]
    result["Adapt full"] = local["Full prefix"]
    return result.loc[[*CLASSICAL, "MLP", *EFFECTS]]
