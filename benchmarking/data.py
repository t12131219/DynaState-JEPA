"""Top-venue standard LTSF dataset & dataloader protocol (Informer / PatchTST / ShuffleMTM aligned).

Key alignment rules:
  - ETTh1 / ETTh2: exact 12 / 4 / 4 month split (train=8640, val=2880, test=2880)
    with standard ``border - context_len`` overlap for val/test windows.
  - weather / electricity / traffic: standard 70% / 10% / 20% chronological split
    with ``border - context_len`` overlap for val/test windows.
  - Train-only StandardScaler fit strictly on ``[0, train_end]``.
  - Default lookback window ``context_len = 336`` (standard LTSF), horizons ``{96, 192, 336, 720}``.
  - Test split uses ``stride = 1`` full window evaluation (zero test subsampling).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Subset

from dynastate_jepa.data.csv_dataset import DATA_ROOT, make_loader
from dynastate_jepa.data.synthetic import SyntheticLagRegimeDataset


DATASET_REGISTRY: Dict[str, Dict[str, object]] = {
    "synthetic": {"csv": None, "channels": 12, "length": 12000, "split_mode": "ratio"},
    "weather": {"csv": "weather.csv", "channels": 21, "split_mode": "ratio"},
    "ETTh1": {"csv": "ETTh1.csv", "channels": 7, "split_mode": "etth"},
    "ETTh2": {"csv": "ETTh2.csv", "channels": 7, "split_mode": "etth"},
    "electricity": {"csv": "electricity.csv", "channels": 321, "split_mode": "ratio"},
    "traffic": {"csv": "traffic.csv", "channels": 862, "split_mode": "ratio"},
}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    num_channels: int
    context_len: int
    is_synthetic: bool


def spread_windows(dataset: Dataset, count: Optional[int]) -> Dataset:
    """Deterministically subsample evenly spaced windows across a dataset."""
    if count is None or len(dataset) <= count:
        return dataset
    indices = [i * (len(dataset) - 1) // max(1, count - 1) for i in range(count)]
    return Subset(dataset, indices)


def get_ood_channel_split(
    num_channels: int,
    holdout_frac: float = 0.25,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Return deterministic (visible_idx, hidden_idx) matching DynaState evaluate_ood."""
    if num_channels < 2:
        return list(range(num_channels)), []
    n_hidden = max(1, round(num_channels * holdout_frac))
    perm = torch.randperm(num_channels, generator=torch.Generator().manual_seed(seed))
    hidden = sorted(perm[:n_hidden].tolist())
    hidden_set = set(hidden)
    visible = [i for i in range(num_channels) if i not in hidden_set]
    return visible, hidden


def ltsf_split_bounds(total_len: int, split: str, context_len: int, split_mode: str = "ratio") -> Tuple[int, int, int]:
    """Return (border_lo, border_hi, train_hi) matching PatchTST / Informer / DLinear."""
    if split_mode == "etth":
        # Standard ETT-hour 12 / 4 / 4 months (8640 / 2880 / 2880)
        b_train = 12 * 30 * 24
        b_val = 16 * 30 * 24
        b_test = min(total_len, 20 * 30 * 24)
        bounds = {
            "train": (0, b_train),
            "val": (b_train - context_len, b_val),
            "test": (b_val - context_len, b_test),
        }
        train_hi = b_train
    else:
        # Standard custom CSV 70% / 10% / 20% (PatchTST / Autoformer Dataset_Custom)
        num_train = int(total_len * 0.7)
        num_test = int(total_len * 0.2)
        num_val = total_len - num_train - num_test
        bounds = {
            "train": (0, num_train),
            "val": (num_train - context_len, num_train + num_val),
            "test": (total_len - num_test - context_len, total_len),
        }
        train_hi = num_train
    if split not in bounds:
        raise ValueError(f"Unknown split '{split}'")
    lo, hi = bounds[split]
    return max(0, lo), hi, train_hi


_CSV_CACHE: Dict[str, Tuple[torch.Tensor, int]] = {}


class StandardLTSFDataset(Dataset):
    """Standard LTSF CSV dataset with Informer/PatchTST split boundaries & train-only scaling."""

    def __init__(
        self,
        csv_name: str,
        *,
        context_len: int = 336,
        horizon: int = 96,
        split: str = "train",
        stride: int = 1,
        split_mode: str = "ratio",
    ) -> None:
        if min(context_len, stride) < 1 or horizon < 0:
            raise ValueError("Invalid window dimensions")
        cache_key = f"{csv_name}::{split_mode}"
        if cache_key not in _CSV_CACHE:
            frame = pd.read_csv(DATA_ROOT / csv_name)
            if "date" in frame:
                dates = pd.to_datetime(frame.pop("date"), errors="raise", format="mixed")
                frame = frame.loc[dates.sort_values(kind="stable").index]
            raw = frame.to_numpy(dtype="float32")
            _, _, train_hi = ltsf_split_bounds(len(raw), "train", context_len, split_mode=split_mode)
            scaler = StandardScaler().fit(raw[:train_hi])
            scaled = torch.from_numpy(scaler.transform(raw).astype("float32"))
            if not torch.isfinite(scaled).all():
                raise ValueError(f"Non-finite values in {csv_name}")
            _CSV_CACHE[cache_key] = (scaled, len(raw))

        full_values, total_len = _CSV_CACHE[cache_key]
        lo, hi, _ = ltsf_split_bounds(total_len, split, context_len, split_mode=split_mode)
        self.values = full_values[lo:hi]
        self.context_len = context_len
        self.horizon = horizon
        self.starts = range(0, len(self.values) - context_len - horizon + 1, stride)
        if not self.starts:
            raise ValueError(
                f"{csv_name} split='{split}' length={len(self.values)} is shorter than "
                f"context_len({context_len}) + horizon({horizon})"
            )

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.starts[index]
        e = s + self.context_len
        return self.values[s:e], self.values[e : e + self.horizon]


def build_dataset(
    dataset_name: str,
    split: str,
    *,
    context_len: int = 336,
    horizon: int = 0,
    stride: int = 1,
    seed: int = 42,
    data_seed: int = 42,
    max_windows: Optional[int] = None,
) -> Dataset:
    """Construct chronological train/val/test dataset with standard LTSF boundaries.

    ``data_seed`` is decoupled from training ``seed`` so multi-seed runs evaluate on the
    exact same synthetic realization (fixing cross-seed synthetic dataset drift).
    """
    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Valid: {list(DATASET_REGISTRY)}")
    info = DATASET_REGISTRY[dataset_name]
    if dataset_name == "synthetic":
        ds: Dataset = SyntheticLagRegimeDataset(
            length=int(info["length"]),
            channels=int(info["channels"]),
            seq_len=context_len,
            stride=stride,
            split=split,
            seed=data_seed,
            pred_len=horizon,
        )
    else:
        ds = StandardLTSFDataset(
            csv_name=str(info["csv"]),
            context_len=context_len,
            horizon=horizon,
            split=split,
            stride=stride,
            split_mode=str(info["split_mode"]),
        )
    if max_windows is not None and len(ds) > max_windows:
        ds = spread_windows(ds, max_windows)
    return ds


def get_dataset_spec(dataset_name: str, context_len: int = 336) -> DatasetSpec:
    if dataset_name not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset '{dataset_name}'")
    info = DATASET_REGISTRY[dataset_name]
    return DatasetSpec(
        name=dataset_name,
        num_channels=int(info["channels"]),
        context_len=context_len,
        is_synthetic=(dataset_name == "synthetic"),
    )


def make_pretrain_loaders(
    dataset_name: str,
    *,
    context_len: int = 336,
    batch_size: int = 64,
    seed: int = 42,
    quick: bool = False,
) -> Tuple[DataLoader, DataLoader, DatasetSpec]:
    """Build train & val loaders for self-supervised pretraining."""
    spec = get_dataset_spec(dataset_name, context_len=context_len)
    if spec.num_channels > 500:
        batch_size = min(batch_size, 8)
    elif spec.num_channels > 200:
        batch_size = min(batch_size, 32)
    if quick:
        batch_size = min(batch_size, 8)
    train_ds = build_dataset(
        dataset_name,
        "train",
        context_len=context_len,
        horizon=0,
        stride=1,
        seed=seed,
        max_windows=64 if quick else None,
    )
    val_ds = build_dataset(
        dataset_name,
        "val",
        context_len=context_len,
        horizon=0,
        stride=8,
        seed=seed,
        max_windows=16 if quick else 128,
    )
    train_loader = make_loader(train_ds, batch_size=batch_size, sequential_batch=False, seed=seed)
    val_loader = DataLoader(val_ds, batch_size=min(batch_size, 16), shuffle=False)
    return train_loader, val_loader, spec


__all__ = [
    "DATA_ROOT",
    "DATASET_REGISTRY",
    "DatasetSpec",
    "StandardLTSFDataset",
    "build_dataset",
    "get_dataset_spec",
    "get_ood_channel_split",
    "ltsf_split_bounds",
    "make_pretrain_loaders",
    "spread_windows",
]
