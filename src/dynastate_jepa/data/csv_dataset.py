"""Chronological windows and train-only scaling."""

import os
from pathlib import Path

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from .synthetic import chronological_bounds

DATA_ROOT = Path(os.environ.get("DYNASTATE_DATA_ROOT", Path(__file__).resolve().parents[4] / "datasets"))


class MultivariateCSVDataset(Dataset):
    def __init__(self, path, seq_len=128, pred_len=24, split="train", stride=1,
                 sequential_batch=False):
        if min(seq_len, stride) < 1 or pred_len < 0:
            raise ValueError("Invalid window dimensions")
        frame = pd.read_csv(DATA_ROOT / path)
        if "date" in frame:
            # Use physical time for chronological splits even when rows are out of order.
            dates = pd.to_datetime(frame.pop("date"), errors="raise", format="mixed")
            frame = frame.loc[dates.sort_values(kind="stable").index]
        self.columns = list(frame.columns)
        values = frame.to_numpy(dtype="float32")
        train_lo, train_hi = chronological_bounds(len(values), "train")
        self.scaler = StandardScaler().fit(values[train_lo:train_hi])
        lo, hi = chronological_bounds(len(values), split)
        self.values = torch.from_numpy(self.scaler.transform(values[lo:hi]))
        if not torch.isfinite(self.values).all():
            raise ValueError(f"Non-finite values in {path}")
        self.seq_len, self.pred_len = seq_len, pred_len
        self.sequential_batch = sequential_batch
        self.starts = range(0, hi - lo - seq_len - pred_len + 1, stride)
        if not self.starts:
            raise ValueError(f"{split} split is shorter than the requested window")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        end = start + self.seq_len
        return self.values[start:end], self.values[end:end + self.pred_len]

    def loader(self, batch_size, **kwargs):
        return make_loader(self, batch_size, self.sequential_batch, **kwargs)


def make_loader(dataset, batch_size, sequential_batch=False, seed=42, **kwargs):
    return DataLoader(dataset, batch_size=batch_size, shuffle=not sequential_batch,
                      generator=torch.Generator().manual_seed(seed), **kwargs)
