"""Common figures for the three longitudinal notebooks."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image, display
from matplotlib.patches import Rectangle
from validation import MODELS, SEEDS, TASKS

INK, MUTED, TEAL, ORANGE = "#162e40", "#55677a", "#00776c", "#c84b21"
COLORS = dict(
    zip(MODELS, ["#9b7954", "#446bc0", MUTED, ORANGE, "#a04f7d", "#623bab", TEAL], strict=True)
)


def show(fig):
    """Emit the same PNG under the inline and headless Matplotlib backends."""
    with BytesIO() as data:
        fig.savefig(data, format="png", dpi=125, bbox_inches="tight", pad_inches=0.2)
        display(Image(data=data.getvalue()))
    plt.close(fig)


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold", pad=12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, labelsize=9, pad=5)
    ax.grid(axis="y", color="#e1e9ee", lw=0.8)
    ax.set_axisbelow(True)


def comparison(table):
    """All four tasks, alongside paired contrasts in the pooled fit."""
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.1), gridspec_kw={"width_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(wspace=0.12)
    _style(left, "Forecast RMSE   /   lower is better")
    matrix = table.RMSE.unstack().loc[list(TASKS), list(MODELS)]
    left.grid(False)
    left.set(
        xticks=range(4),
        yticks=range(7),
        xticklabels=TASKS,
        yticklabels=MODELS,
        xlim=(-0.5, 3.5),
        ylim=(6.5, -0.5),
    )
    for j, values in enumerate(matrix.to_numpy()):
        for i, value in enumerate(values):
            best = value == min(values)
            left.add_patch(
                Rectangle((j - 0.49, i - 0.47), 0.98, 0.94, color=TEAL if best else "#edf3f6", lw=0)
            )
            left.text(
                j,
                i,
                f"{value:.3f}",
                ha="center",
                va="center",
                color="white" if best else INK,
                weight="bold" if best else "normal",
            )
    _style(right, "Known subjects   /   difference from MLP + residual")
    right.axvline(0, color=MUTED, ls="--", lw=1)
    right.set(ylim=left.get_ylim(), yticks=range(7), yticklabels=[])
    for i, model in enumerate(MODELS):
        row = table.loc["Known", model]
        color = TEAL if row.High < 0 else ORANGE if row.Low > 0 else MUTED
        right.plot([row.Low, row.High], [i, i], color=color, lw=2)
        right.scatter(row.Delta, i, color=color, s=44, edgecolor="white", zorder=3)
    right.set_xlabel("← lower RMSE      Δ and paired 95% interval      higher RMSE →", fontsize=9)
    return fig


def subjects(case, curves, ids=None, seed=SEEDS[0]):
    """Show the same three individuals under a short and a longer history."""
    if ids is None:
        ids = case.frame.id.unique()[[0, 1, 2]]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.1), sharex=True, sharey="col")
    fig.subplots_adjust(wspace=0.18, hspace=0.22, top=0.87)
    rows = curves[(curves.seed == seed) & curves.id.isin(ids)]
    for i, (task, n) in enumerate([("First 3", 3), ("Known", case.prefix)]):
        for j, subject in enumerate(ids):
            ax = axes[i, j]
            sample = rows[(rows.task == task) & (rows.id == subject)]
            ref = sample[sample.model == "Affine"]
            boundary = ref.time.iloc[case.prefix - 1 : case.prefix + 1].mean()
            ax.axvspan(boundary, ref.time.max(), color="#edf5f5")
            ax.plot(
                ref.time, ref.population, ls=":", color=MUTED, lw=2, label="Affine, zero effects"
            )
            for model in ["Mixed ML", "MLP + residual", "Affine"]:
                line = sample[sample.model == model]
                if model != "Affine":
                    line = line[line.future]
                ax.plot(
                    line.time,
                    line.pred,
                    color=COLORS[model],
                    lw=2 if model == "Affine" else 1.6,
                    ls="--" if model == "Mixed ML" else "-",
                    label=model,
                )
            ax.scatter(ref.time[:n], ref.y[:n], s=22, color=INK, zorder=4, label="History")
            future = ref[ref.future]
            ax.scatter(
                future.time,
                future.y,
                s=30,
                facecolor="white",
                edgecolor=INK,
                zorder=4,
                label="Target",
            )
            _style(ax, f"ID {subject}" if i == 0 else "")
            if j == 0:
                ax.set_ylabel(f"{task}\n{case.response}", color=INK)
            if i == 1:
                ax.set_xlabel(case.time)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        ncols=6,
        frameon=False,
        fontsize=9,
    )
    return fig


def diagnostics(case, curves, times):
    """Average curves, error at each forecast step and optimization cost."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    fig.subplots_adjust(wspace=0.42)
    known = curves[curves.task == "Known"]
    mean = (
        known[known.model == "Affine"].groupby("visit")[["y", "time", "population", "pred"]].mean()
    )
    ax = axes[0]
    _style(ax, "Mean response")
    ax.axvspan(
        mean.time.iloc[case.prefix - 1 : case.prefix + 1].mean(), mean.time.max(), color="#edf5f5"
    )
    ax.plot(mean.time, mean.population, color=MUTED, ls=":", lw=2, label="Affine, zero effects")
    ax.plot(mean.time, mean.pred, color=TEAL, lw=2, label="Affine, fitted effects")
    ax.scatter(mean.time, mean.y, color=INK, s=15, zorder=3, label="Observed")
    ax.set(xlabel=case.time, ylabel=case.response)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False, fontsize=9)
    ax = axes[1]
    _style(ax, "RMSE by forecast step")
    future = known[known.future]
    error = future.assign(square=(future.y - future.pred) ** 2)
    for model in ["MLP", "MLP + residual", "Mixed ML", "Intercept", "Slope", "Affine"]:
        rmse = error[error.model == model].groupby("visit").square.mean().pow(0.5)
        ax.plot(rmse.index - case.prefix, rmse, color=COLORS[model], marker="o", ms=3, label=model)
    ax.set(
        xticks=np.arange(1, len(mean) - case.prefix + 1),
        xlabel="Visit after cutoff",
        ylim=(0, None),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2, frameon=False, fontsize=9)
    ax = axes[2]
    _style(ax, "Training time per fold")
    values = times.Pooled * 1000
    ax.barh(values.index, values, color=[COLORS[m] for m in values.index], height=0.62)
    for i, v in enumerate(values):
        ax.text(v + values.max() * 0.03, i, f"{v:.1f}", color=INK, va="center", fontsize=9)
    ax.set(xlim=(0, values.max() * 1.28), xlabel="Median time (ms)")
    ax.invert_yaxis()
    ax.grid(False)
    return fig


def calibration(effects):
    """Compare observable shift and slope against the known synthetic truth."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.subplots_adjust(wspace=0.25)
    for ax, key in zip(axes, ["shift", "slope"], strict=True):
        _style(ax, key.capitalize() + " recovery")
        for task, color in [("First 3", ORANGE), ("Known", TEAL)]:
            data = effects[(effects.model == "Affine") & (effects.task == task)]
            target = data[key]
            estimate = data["estimated_" + key]
            rmse = np.sqrt(((target - estimate) ** 2).mean())
            ax.scatter(
                target,
                estimate,
                s=13,
                alpha=0.45,
                color=color,
                edgecolor="none",
                label=f"{task}    RMSE {rmse:.3f}",
            )
        low, high = ax.get_xlim()
        ax.plot([low, high], [low, high], "--", lw=1, color=INK)
        ax.set(xlabel="Simulated", ylabel="Estimated")
        ax.legend(frameon=False, fontsize=9)
    return fig


def uncertainty_panels(curves, ids, cutoff, *, real=False):
    """Show the two uncertainty sources in response units for four subjects."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=not real)
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.10, top=0.80, hspace=0.38, wspace=0.13)
    title = "RatWeight  /  forecasts after week 8" if real else "How much does one history tell us?"
    fig.suptitle(title, x=0.07, y=0.98, ha="left", fontsize=18, weight="bold", color=INK)
    for ax, label in zip(axes.flat, ids, strict=True):
        df = curves.loc[curves.id == label].sort_values("visit")
        n = df.known.sum()
        history = f"{n} observed" if n else "unseen"
        prefix = f"Rat {label}" if real else f"Subject {label:03d}"
        _style(ax, f"{prefix}   /   {history}")
        x, y = df.visit, df.pred
        ax.axvline(cutoff + 0.5, color=MUTED, lw=1, ls=":")
        ax.fill_between(x, df.low, df.high, color="#e1e9fa", label="95% observation interval")
        ax.fill_between(x, y - df.sd, y + df.sd, color="#8ad6cb", label="±1 SD from effects")
        ax.plot(
            x,
            df.reference,
            color="#785496",
            lw=1.6,
            ls="--",
            label="Zero effects" if real else "True curve",
        )
        ax.plot(x, y, color=TEAL, lw=2.2, label="Predictive mean")
        for mask, color, name in [(df.known, INK, "Observed"), (x > cutoff, ORANGE, "Held out")]:
            ax.scatter(
                x[mask],
                df.y[mask],
                s=28,
                color=color,
                edgecolor="white",
                lw=0.7,
                zorder=5,
                label=name,
            )
        ax.set_xlim(0.6, x.max() + 0.4)
        ax.set_xticks([1, 4, 8, 10, 12, 14] if real else [1, 5, 10, 15, 20, 24, 28])
    for ax in axes[1]:
        ax.set_xlabel("Week" if real else "Visit", color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("Weight (g)" if real else "Response", color=MUTED)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.06, 0.93),
        frameon=False,
        ncol=6,
        fontsize=9,
        columnspacing=1.3,
        labelcolor=INK,
    )
    return fig


def variance_components(table):
    """Decompose the predictive variance and compare coverage across histories."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.8))
    fig.subplots_adjust(wspace=0.25, top=0.8, bottom=0.17)
    _style(left, "Where does prediction variance come from?")
    _style(right, "How often do the 95% intervals cover?")
    ticks = np.arange(len(table))
    left.bar(ticks, table.noise, width=0.58, color="#9ab4e6", label="Observation noise")
    left.bar(
        ticks, table.effect, bottom=table.noise, width=0.58, color=TEAL, label="Effect uncertainty"
    )
    left.legend(frameon=False, loc="upper right", fontsize=9)
    right.axhline(95, color=MUTED, ls="--", lw=1)
    right.scatter(ticks, 100 * table.coverage, color=TEAL, s=60, zorder=3)
    for i, pct in enumerate(100 * table.coverage):
        right.text(i, pct + 0.6, f"{pct:.1f}%", ha="center", color=INK, fontsize=10)
    right.set(ylim=(90, 101), xlim=(-0.5, len(ticks) - 0.5), yticks=[90, 95, 100])
    for ax in (left, right):
        ax.set(xticks=ticks, xticklabels=table.index)
        ax.set_xlabel("Number of observations", color=MUTED)
    return fig


def horizon_metrics(table):
    """Report pointwise calibration and absolute uncertainty in the same weeks."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 3.8))
    fig.subplots_adjust(wspace=0.25, top=0.8, bottom=0.17)
    _style(left, "RatWeight  /  coverage by forecast week")
    _style(right, "How large are the errors?   (g)")
    x = table.index
    left.axhline(95, color=MUTED, ls="--", lw=1.2, label="95% target")
    left.plot(x, 100 * table.coverage, color=TEAL, lw=2, marker="o")
    left.set(ylim=(min(80, 100 * table.coverage.min() - 3), 101), ylabel="Coverage (%)")
    left.legend(frameon=False, loc="lower left", fontsize=9)
    for name, label, colour in [
        ("rmse_g", "RMSE", ORANGE),
        ("effect_sd_g", "Effect SD", TEAL),
        ("noise_sd_g", "Noise SD", "#785496"),
    ]:
        right.plot(x, table[name], color=colour, marker="o", lw=2, label=label)
    right.set_ylim(bottom=0, top=table.rmse_g.max() * 1.35)
    right.legend(frameon=False, loc="upper left", fontsize=9, ncol=3)
    for ax in (left, right):
        ax.set_xticks(x)
        ax.set_xlabel("Week", color=MUTED)
    return fig
