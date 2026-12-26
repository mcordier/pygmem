import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from pygmem import networks
from pygmem.dataset import Dataset_gmem


class GMEM:
    """Original single-factor estimator. Use integer IDs in [0, n_groups)."""

    def __init__(
        self,
        n_X,
        n_Z,
        n_groups,
        theta=lambda x: x,
        enc_in=(),
        enc_out=(),
        max_iterations=1,
        criterion=None,
    ):
        self.n_groups = n_groups
        self.enc_in = enc_in
        self.enc_out = enc_out

        if (len(self.enc_in) + len(self.enc_out)) > 0:
            self.model = networks.MemeNet(n_X, n_Z, n_groups, enc_in, enc_out)
        else:
            self.model = networks.LinearMixedEffects_fast(n_X, n_Z, n_groups)

        self.theta = theta
        self.criterion = criterion
        self.max_iterations = max_iterations

    def _dataset(self, df, X, Z, groups, y=None):
        data = Dataset_gmem(df, X, Z, groups, y)
        if len(data) and (data.group_ids.min() < 0 or data.group_ids.max() >= self.n_groups):
            raise ValueError("Unknown group ID")
        return data

    @torch.inference_mode()
    def predict(self, df, X, Z, groups) -> np.ndarray:
        """Return predictions in input order without modifying the input or training mode."""
        data = self._dataset(df, X, Z, groups)
        training = self.model.training
        try:
            self.model.eval()
            scores = self.model(data.x, data.z, data.group_ids)
            return self.theta(scores).reshape(-1).numpy()
        finally:
            self.model.train(training)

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
    ):
        """Fit both parameter groups with separate Adam learning rates.

        A custom criterion consumes predictions on the response scale.
        With torch.exp and torch.sigmoid the defaults operate on raw scores.
        """
        if any(arg is not None for arg in (X_val, Z_val, groups_val, y_val)):
            raise ValueError("Evaluate validation data separately with predict")
        dataset = self._dataset(df, X, Z, groups, y)
        if not len(dataset):
            raise ValueError("Empty training data")
        if reset_weights:
            for layer in self.model.modules():
                if isinstance(layer, torch.nn.Linear):
                    layer.reset_parameters()
        self.dataset = dataset
        self.model.train()
        random = list(self.model.linears.parameters())
        random_ids = {id(p) for p in random}
        fixed = [p for p in self.model.parameters() if id(p) not in random_ids]
        optimizer = torch.optim.Adam(
            [
                {"params": fixed, "lr": lr_f},
                {"params": random, "lr": lr_r},
            ]
        )
        batches = DataLoader(dataset, batch_size=100, shuffle=True)
        for _ in range(self.max_iterations * epochs):
            for batch in batches:
                optimizer.zero_grad()
                scores = self.model(batch["x"], batch["z"], batch["group_ids"])
                loss = self._loss(scores, batch["y"])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                optimizer.step()
        if visualize:
            pred = self.predict(df, X, Z, groups)
            for group in dataset.grp_unique_ids:
                mask = dataset.group_ids.numpy() == group
                x = dataset.x[mask, 0]
                plt.scatter(x, dataset.y[mask], label="observed")
                plt.scatter(x, pred[mask], label="predicted")
                plt.legend()
                plt.show()
        if save_model:
            os.makedirs("model_dir", exist_ok=True)
            self.save("model_dir")
        return self

    def _loss(self, scores, target):
        if self.criterion is not None:
            return self.criterion(self.theta(scores), target)
        if self.theta is torch.exp:
            return torch.nn.functional.poisson_nll_loss(scores, target)
        if self.theta is torch.sigmoid:
            return torch.nn.functional.binary_cross_entropy_with_logits(scores, target)
        return torch.nn.functional.mse_loss(self.theta(scores), target)

    @staticmethod
    def get_model_path(model_dir, step=0):
        name = f"Glmem_{step}.pkl" if step else "Glmem.pkl"
        return os.path.join(model_dir, name)

    def load(self, model_dir, step=0):
        """Strictly restore weights, rejecting incomplete legacy neural checkpoints."""
        state = torch.load(self.get_model_path(model_dir, step), weights_only=True)
        self.model.load_state_dict(state)

    def save(self, model_dir, step=0):
        """Save all weights, including the encoder and decoder."""
        torch.save(self.model.state_dict(), self.get_model_path(model_dir, step))
