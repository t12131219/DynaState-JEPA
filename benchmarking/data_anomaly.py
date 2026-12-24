from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def _resolve_ad_root() -> Path:
    env_root = os.environ.get("DYNASTATE_DATA_ROOT")
    candidates: List[Path] = []
    if env_root:
        candidates.append(Path(env_root) / "anomaly")
    candidates.extend([
        Path(__file__).resolve().parents[2] / "datasets" / "anomaly",
        Path(__file__).resolve().parents[1] / "datasets" / "anomaly",
        Path("/workspace/datasets/anomaly"),
    ])
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


AD_DATA_ROOT = _resolve_ad_root()

MTSAD_5_DATASETS: List[str] = [
    "SMD",
    "MSL",
    "SMAP",
    "PSM",
    "SWaT",
]


def _clean_array(arr: np.ndarray, ref_medians: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.where(np.isinf(arr), np.nan, arr)
    if ref_medians is None:
        with np.errstate(all="ignore"):
            ref_medians = np.nanmedian(arr, axis=0)
        ref_medians = np.where(np.isnan(ref_medians), 0.0, ref_medians).astype(np.float32)
    nan_mask = np.isnan(arr)
    if nan_mask.any():
        inds = np.where(nan_mask)
        arr = arr.copy()
        arr[inds] = np.take(ref_medians, inds[1])
    return arr, ref_medians


def load_mtsad_dataset(
    dataset_name: str,
    *,
    root: Path = AD_DATA_ROOT,
) -> Dict[str, object]:
    """Load official Time-Series-Library MTSAD datasets (SMD, MSL, SMAP, PSM, SWaT)
    with train-only StandardScaler (zero test leakage).
    """
    ds_dir = root / dataset_name
    cache_path = ds_dir / f"{dataset_name}_scaled.npz"

    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        x_train = data["x_train"].astype(np.float32)
        x_test = data["x_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64)
    else:
        if dataset_name in ("SMD", "MSL", "SMAP"):
            x_train = np.load(ds_dir / f"{dataset_name}_train.npy")
            x_test = np.load(ds_dir / f"{dataset_name}_test.npy")
            y_test = np.load(ds_dir / f"{dataset_name}_test_label.npy").reshape(-1).astype(np.int64)
        elif dataset_name == "PSM":
            tr_df = pd.read_csv(ds_dir / "train.csv")
            te_df = pd.read_csv(ds_dir / "test.csv")
            lb_df = pd.read_csv(ds_dir / "test_label.csv")
            x_train = tr_df.iloc[:, 1:].to_numpy(dtype=np.float32)
            x_test = te_df.iloc[:, 1:].to_numpy(dtype=np.float32)
            y_test = lb_df.iloc[:, 1].to_numpy(dtype=np.int64).reshape(-1)
        elif dataset_name == "SWaT":
            tr_df = pd.read_csv(ds_dir / "swat_train.csv", header=1, low_memory=False)
            te_df = pd.read_csv(ds_dir / "swat2.csv", low_memory=False)
            tr_df.columns = [str(c).strip() for c in tr_df.columns]
            te_df.columns = [str(c).strip() for c in te_df.columns]
            # Drop timestamp & label columns cleanly
            for col in ("Timestamp", "Normal/Attack"):
                if col in tr_df.columns:
                    tr_df = tr_df.drop(columns=[col])
            if "Timestamp" in te_df.columns:
                te_df = te_df.drop(columns=["Timestamp"])
            if "Normal/Attack" in te_df.columns:
                raw_y = te_df.pop("Normal/Attack")
                if raw_y.dtype == object:
                    y_test = (raw_y.astype(str).str.strip().str.lower() != "normal").astype(np.int64).to_numpy()
                else:
                    y_test = (raw_y.to_numpy(dtype=np.float32) > 0.5).astype(np.int64)
            else:
                raw_y = te_df.iloc[:, -1]
                te_df = te_df.iloc[:, :-1]
                if raw_y.dtype == object:
                    y_test = (raw_y.astype(str).str.strip().str.lower() != "normal").astype(np.int64).to_numpy()
                else:
                    y_test = (raw_y.to_numpy(dtype=np.float32) > 0.5).astype(np.int64)
            common_cols = [c for c in tr_df.columns if c in te_df.columns]
            if not common_cols:
                raise RuntimeError(f"No common feature columns in SWaT: tr={list(tr_df.columns)[:5]} te={list(te_df.columns)[:5]}")
            x_train = tr_df[common_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
            x_test = te_df[common_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        else:
            raise ValueError(f"Unknown MTSAD dataset: {dataset_name}")

        x_train, med = _clean_array(x_train, None)
        x_test, _ = _clean_array(x_test, med)
        y_test = (y_test > 0).astype(np.int64)

        # Ensure lengths match
        min_te = min(len(x_test), len(y_test))
        x_test = x_test[:min_te]
        y_test = y_test[:min_te]

        # Train-only StandardScaler (handle zero-variance channels safely)
        scaler = StandardScaler().fit(x_train)
        scaler.scale_ = np.where(scaler.scale_ < 1e-6, 1.0, scaler.scale_)
        x_train = np.clip(scaler.transform(x_train), -20.0, 20.0).astype(np.float32)
        x_test = np.clip(scaler.transform(x_test), -20.0, 20.0).astype(np.float32)

        np.savez_compressed(cache_path, x_train=x_train, x_test=x_test, y_test=y_test)

    return {
        "name": dataset_name,
        "x_train": x_train,
        "x_test": x_test,
        "y_test": y_test,
        "num_channels": int(x_train.shape[1]),
        "train_len": int(x_train.shape[0]),
        "test_len": int(x_test.shape[0]),
        "anomaly_ratio": float(y_test.mean()),
    }


class SlidingWindowADDataset(Dataset):
    """Sliding window dataset for MTSAD pretraining / scoring."""

    def __init__(
        self,
        data: np.ndarray,
        win_size: int = 96,
        stride: int = 48,
        max_windows: int | None = None,
    ) -> None:
        self.data = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
        self.win_size = int(win_size)
        n = len(data)
        starts = list(range(0, max(1, n - win_size + 1), max(1, stride)))
        # Ensure tail coverage for test evaluation
        if n >= win_size and (not starts or starts[-1] + win_size < n):
            starts.append(n - win_size)
        if max_windows is not None and len(starts) > max_windows:
            idx = np.linspace(0, len(starts) - 1, num=max_windows, dtype=int)
            starts = [starts[i] for i in idx]
        self.starts = starts

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        s = self.starts[idx]
        return self.data[s : s + self.win_size], s
