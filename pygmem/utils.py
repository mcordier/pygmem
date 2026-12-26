"""Small helpers for the original examples."""

import numpy as np
import torch


def plot_data(regression_type, X, y, predictions=None, figure_file=None):
    """Plot observed and predicted values, optionally saving the figure."""
    import matplotlib.pyplot as plt

    plt.scatter(X, y, s=80, label="True labels", alpha=0.2)
    if predictions is not None:
        if regression_type == "Classification":
            predictions = np.argmax(predictions, axis=1)
        plt.scatter(X, predictions, s=10, label="Predictions")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"{regression_type} data")
    plt.legend()
    if figure_file is not None:
        plt.savefig(figure_file)
    plt.show()


def weighted_mse_loss(inputs: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean squared error weighted by one plus each observed count."""
    weights = target + 1
    return (weights * (inputs - target).square()).sum() / weights.sum()
