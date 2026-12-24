from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def _resolve_cls_root() -> Path:
    env_root = os.environ.get("DYNASTATE_DATA_ROOT")
    candidates: List[Path] = []
    if env_root:
        candidates.append(Path(env_root) / "classification")
    candidates.extend([
        Path(__file__).resolve().parents[2] / "datasets" / "classification",
        Path(__file__).resolve().parents[1] / "datasets" / "classification",
        Path("/workspace/datasets/classification"),
    ])
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


CLS_DATA_ROOT = _resolve_cls_root()

UEA_10_DATASETS: List[str] = [
    "EthanolConcentration",
    "FaceDetection",
    "Handwriting",
    "Heartbeat",
    "JapaneseVowels",
    "PEMS-SF",
    "SelfRegulationSCP1",
    "SelfRegulationSCP2",
    "SpokenArabicDigits",
    "UWaveGestureLibrary",
]


def _parse_ts_file_fast(path: Path) -> Tuple[List[np.ndarray], List[str]]:
    """Fast streaming parser for UEA multivariate .ts files.

    Returns:
        series_list: list of arrays each with shape (L_i, C) in float32.
        labels: list of string class labels.
    """
    series_list: List[np.ndarray] = []
    labels: List[str] = []
    in_data = False

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if not in_data:
                if line.lower().startswith("@data"):
                    in_data = True
                continue
            parts = line.split(":")
            if len(parts) < 2:
                continue
            label = parts[-1].strip()
            dim_strs = parts[:-1]
            dims: List[np.ndarray] = []
            max_len = 0
            for ds in dim_strs:
                vals = [
                    np.nan if (v == "?" or v == "" or v.lower() == "nan") else float(v)
                    for v in ds.split(",")
                ]
                arr = np.asarray(vals, dtype=np.float32)
                dims.append(arr)
                if len(arr) > max_len:
                    max_len = len(arr)
            # Align any per-dimension length jitter within a single instance
            mat = np.zeros((max_len, len(dims)), dtype=np.float32)
            for c, arr in enumerate(dims):
                if len(arr) == max_len:
                    mat[:, c] = arr
                elif len(arr) > 0:
                    mat[: len(arr), c] = arr
                    if len(arr) < max_len:
                        mat[len(arr) :, c] = arr[-1]
            series_list.append(mat)
            labels.append(label)
    return series_list, labels


def _resize_series_to_fixed_len(mat: np.ndarray, target_len: int) -> np.ndarray:
    """Convert (L_i, C) series to (target_len, C) preserving shape without leakage.

    - If L_i == target_len: copy as-is.
    - If L_i > target_len: linear interpolation downsample to target_len.
    - If L_i < target_len: edge-pad at the left/right or interpolate? For short variable-length
      UEA series (e.g. JapaneseVowels L=7..29, FaceDetection L=62), linear interpolation to
      target_len preserves full temporal geometry and avoids dead zero-padded patches.
    """
    # Fill NaNs along time axis via linear interpolation / 0 fallback
    if np.isnan(mat).any():
        L, C = mat.shape
        x_idx = np.arange(L, dtype=np.float32)
        for c in range(C):
            col = mat[:, c]
            valid = ~np.isnan(col)
            if not valid.any():
                mat[:, c] = 0.0
            elif not valid.all():
                mat[:, c] = np.interp(x_idx, x_idx[valid], col[valid]).astype(np.float32)

    L, C = mat.shape
    if L == target_len:
        return mat.astype(np.float32, copy=False)
    src_x = np.linspace(0.0, 1.0, num=L, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
    out = np.empty((target_len, C), dtype=np.float32)
    for c in range(C):
        out[:, c] = np.interp(dst_x, src_x, mat[:, c]).astype(np.float32)
    return out


def _choose_target_len(lengths: List[int], patch_len: int = 12, min_len: int = 96, max_len: int = 384) -> int:
    """Pick a clean multiple of patch_len within [min_len, max_len]."""
    p95 = int(np.percentile(lengths, 95))
    clamped = max(min_len, min(max_len, p95))
    # Round to nearest multiple of patch_len
    n_patches = max(min_len // patch_len, int(round(clamped / patch_len)))
    return n_patches * patch_len


def load_uea_dataset(
    dataset_name: str,
    *,
    root: Path = CLS_DATA_ROOT,
    patch_len: int = 12,
    min_len: int = 96,
    max_len: int = 384,
) -> Dict[str, object]:
    """Load official UEA Train/Test split with fast .npz cache and train-only StandardScaler."""
    ds_dir = root / dataset_name
    cache_path = ds_dir / f"{dataset_name}_p{patch_len}_{min_len}_{max_len}.npz"

    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=False)
        x_train = data["x_train"].astype(np.float32)
        y_train = data["y_train"].astype(np.int64)
        x_test = data["x_test"].astype(np.float32)
        y_test = data["y_test"].astype(np.int64)
        num_classes = int(data["num_classes"])
    else:
        tr_path = ds_dir / f"{dataset_name}_TRAIN.ts"
        te_path = ds_dir / f"{dataset_name}_TEST.ts"
        if not tr_path.exists() or not te_path.exists():
            raise FileNotFoundError(f"Missing UEA .ts files for {dataset_name} in {ds_dir}")

        tr_list, tr_labels = _parse_ts_file_fast(tr_path)
        te_list, te_labels = _parse_ts_file_fast(te_path)

        classes = sorted(set(tr_labels) | set(te_labels))
        cls_to_idx = {c: i for i, c in enumerate(classes)}
        y_train = np.asarray([cls_to_idx[c] for c in tr_labels], dtype=np.int64)
        y_test = np.asarray([cls_to_idx[c] for c in te_labels], dtype=np.int64)
        num_classes = len(classes)

        target_len = _choose_target_len(
            [m.shape[0] for m in tr_list],
            patch_len=patch_len,
            min_len=min_len,
            max_len=max_len,
        )
        x_train = np.stack([_resize_series_to_fixed_len(m, target_len) for m in tr_list], axis=0)
        x_test = np.stack([_resize_series_to_fixed_len(m, target_len) for m in te_list], axis=0)

        # Zero-leakage train-only channel standardization
        n_tr, L, C = x_train.shape
        scaler = StandardScaler().fit(x_train.reshape(-1, C))
        x_train = scaler.transform(x_train.reshape(-1, C)).reshape(n_tr, L, C).astype(np.float32)
        x_test = scaler.transform(x_test.reshape(-1, C)).reshape(x_test.shape[0], L, C).astype(np.float32)
        x_train = np.nan_to_num(x_train, nan=0.0, posinf=0.0, neginf=0.0)
        x_test = np.nan_to_num(x_test, nan=0.0, posinf=0.0, neginf=0.0)

        np.savez_compressed(
            cache_path,
            x_train=x_train,
            y_train=y_train,
            x_test=x_test,
            y_test=y_test,
            num_classes=np.int64(num_classes),
        )

    return {
        "name": dataset_name,
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
        "num_classes": num_classes,
        "seq_len": int(x_train.shape[1]),
        "num_channels": int(x_train.shape[2]),
    }


class UEATensorDataset(Dataset):
    """Simple PyTorch Dataset wrapping (N, L, C) and (N,) labels."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]
