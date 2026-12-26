"""Tabular adapter for the original GMEM estimator."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class Dataset_gmem(Dataset):
    """Tensor view of tabular features and one integer group per observation."""

    def __init__(self, data, X, Z, group_ids, y=None, transform=None, *, dtype=None, device=None):
        ids = np.asarray(group_ids)
        if ids.shape != (len(data),) or (ids.size and ids.dtype.kind not in "iu"):
            raise ValueError("Expected one integer group ID per row")
        self.grp_unique_ids = np.unique(ids)
        self.data = data

        def matrix(columns):
            if isinstance(data, pd.DataFrame):
                values = data[columns].to_numpy(dtype=np.float64)
            elif isinstance(data, np.ndarray):
                values = data[:, columns]
            else:
                raise TypeError("Expected a DataFrame or NumPy array")
            if values.ndim == 1:
                values = values[:, None]
            if values.ndim != 2 or len(values) != len(data):
                raise ValueError("Expected one feature vector per row")
            return torch.tensor(
                values.copy(), dtype=dtype or torch.get_default_dtype(), device=device
            )

        self.x, self.z = matrix(X), matrix(Z)
        self.y = None if y is None else matrix(y)
        if self.y is not None and self.y.shape != (len(data), 1):
            raise ValueError("Expected one target column")
        self.group_ids = torch.tensor(ids.copy(), dtype=torch.long, device=device)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        sample = {"x": self.x[index], "z": self.z[index], "group_ids": self.group_ids[index]}
        if self.y is not None:
            sample["y"] = self.y[index]
        return self.transform(sample) if self.transform else sample
