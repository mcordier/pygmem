import os
from collections.abc import Callable, Sequence
from typing import Self

import numpy as np
import torch

from . import networks
from ._training import (
    LINKS,
    Criterion,
    OptimizerFactory,
    Strategy,
    evaluating,
    identity,
    mean_loss,
    optimize,
    response,
    validate_targets,
    validate_training,
)
from .dataset import Dataset_gmem


class GMEM:
    """Original single-factor estimator. Use integer IDs in [0, n_groups)."""

    def __init__(
        self,
        n_X: int,
        n_Z: int,
        n_groups: int,
        theta: Callable[[torch.Tensor], torch.Tensor] | None = None,
        enc_in: Sequence[int] = (),
        enc_out: Sequence[int] = (),
        max_iterations: int = 1,
        criterion: Criterion | None = None,
        *,
        family: str | None = None,
    ):
        if n_groups < 1 or max_iterations < 1:
            raise ValueError("Expected positive n_groups and max_iterations")
        if family is not None:
            if theta is not None or family not in LINKS:
                raise ValueError("Choose a supported family or supply theta separately")
            theta = LINKS[family]
        self.n_groups = n_groups
        self.n_X, self.n_Z = n_X, n_Z
        self.enc_in = enc_in
        self.enc_out = enc_out

        if enc_in or enc_out:
            self.model = networks.MemeNet(n_X, n_Z, n_groups, enc_in, enc_out)
        else:
            self.model = networks.LinearMixedEffects_fast(n_X, n_Z, n_groups)

        self.theta = identity if theta is None else theta
        self.family = next((name for name, link in LINKS.items() if self.theta is link), "custom")
        self.criterion = criterion
        self.max_iterations = max_iterations

    def _dataset(self, df, X, Z, groups, y=None):
        param = next(self.model.parameters())
        data = Dataset_gmem(df, X, Z, groups, y, dtype=param.dtype, device=param.device)
        if data.x.size(1) != self.n_X or data.z.size(1) != self.n_Z:
            raise ValueError("Feature dimensions must match n_X and n_Z")
        if len(data) and (data.group_ids.min() < 0 or data.group_ids.max() >= self.n_groups):
            raise ValueError("Unknown group ID")
        return data

    @torch.inference_mode()
    def predict(self, df, X, Z, groups) -> np.ndarray:
        """Return predictions in input order without modifying the input or training mode."""
        data = self._dataset(df, X, Z, groups)
        return self._predict(data).cpu().numpy()

    @torch.no_grad()
    def _predict(self, data):
        with evaluating(self.model):
            scores = self.model(data.x, data.z, data.group_ids)
            return response(scores, self.theta).reshape(-1)

    def fit(
        self,
        df,
        X,
        Z,
        groups,
        y,
        X_val=None,
        Z_val=None,
        groups_val=None,
        y_val=None,
        lr_f=0.001,
        lr_r=0.001,
        epochs=2000,
        reset_weights=False,
        save_model=True,
        visualize=False,
        *,
        strategy: Strategy = "joint",
        block_size: int | None = None,
        optimizer: OptimizerFactory = torch.optim.Adam,
    ) -> Self:
        """Fit shared and group parameters with separate learning rates.

        In alternating mode each block runs for epochs passes by default.
        Set block_size=1 to switch after every pass.

        A custom criterion consumes predictions on the response scale.
        With torch.exp and torch.sigmoid the defaults operate on raw scores.
        """
        if any(arg is not None for arg in (X_val, Z_val, groups_val, y_val)):
            raise ValueError("Evaluate validation data separately with predict")
        block_size = epochs if block_size is None else block_size
        validate_training(epochs, block_size, strategy, lr_f, lr_r)
        dataset = self._dataset(df, X, Z, groups, y)
        if dataset.y is None:
            raise ValueError("Expected one target column")
        if not len(dataset):
            raise ValueError("Empty training data")
        validate_targets(dataset.y, self.family)
        if reset_weights:
            for layer in self.model.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.reset_parameters()
        self.dataset = dataset
        random = [p for p in self.model.linears.parameters() if p.requires_grad]
        individual = set(random)
        fixed = [p for p in self.model.parameters() if p.requires_grad and p not in individual]

        def losses():
            rows = torch.randperm(len(dataset), device=dataset.x.device)
            for batch in rows.split(100):
                scores = self.model(dataset.x[batch], dataset.z[batch], dataset.group_ids[batch])
                yield mean_loss(scores, dataset.y[batch], self.theta, self.criterion)

        optimize(
            losses,
            fixed,
            random,
            epochs=self.max_iterations * epochs,
            lr=lr_f,
            lr_effects=lr_r,
            strategy=strategy,
            block_size=block_size,
            optimizer=optimizer,
        )
        pred = self._predict(dataset)
        if visualize:
            import matplotlib.pyplot as plt

            for group in dataset.grp_unique_ids:
                mask = dataset.group_ids == int(group)
                x = dataset.x[mask, 0].cpu()
                plt.scatter(x, dataset.y[mask].cpu(), label="observed")
                plt.scatter(x, pred[mask].cpu(), label="predicted")
                plt.legend()
                plt.show()
        if save_model:
            os.makedirs("model_dir", exist_ok=True)
            self.save("model_dir")
        return self

    @staticmethod
    def get_model_path(model_dir, step=0):
        name = f"Glmem_{step}.pkl" if step else "Glmem.pkl"
        return os.path.join(model_dir, name)

    def load(self, model_dir, step=0):
        """Strictly restore weights, rejecting incomplete legacy neural checkpoints."""
        state = torch.load(
            self.get_model_path(model_dir, step), weights_only=True, map_location="cpu"
        )
        if isinstance(self.model, networks.MemeNet):
            # Early neural snapshots registered the same layers under two names
            # and broadcast a single fixed response over the decoder inputs.
            state = {k: v for k, v in state.items() if not k.startswith(("linear_f.", "linears."))}
            for name, p in self.model.linear_f.named_parameters():
                key = "linear_mixed_effects.linear_f." + name
                if key in state and state[key].size(0) == 1:
                    state[key] = state[key].expand_as(p)

        self.model.load_state_dict(state)

    def save(self, model_dir, step=0):
        """Save all weights, including the encoder and decoder."""
        torch.save(self.model.state_dict(), self.get_model_path(model_dir, step))
