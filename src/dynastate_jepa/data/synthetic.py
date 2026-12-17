"""White-box lagged sensor system. Adjacency is indexed [receiver, source]."""

import numpy as np
import torch
from torch.utils.data import Dataset


def chronological_bounds(length, split):
    train, val = int(.7 * length), int(.8 * length)
    return {"train": (0, train), "val": (train, val), "test": (val, length),
            "all": (0, length)}[split]


class SyntheticLagRegimeDataset(Dataset):
    def __init__(self, length=12000, channels=12, seq_len=128, stride=1,
                 split="all", seed=42, pred_len=0):
        if channels < 2 or length < 1 or min(seq_len, stride) < 1 or pred_len < 0:
            raise ValueError("Invalid synthetic dimensions")
        rng = np.random.default_rng(seed)
        regime = np.empty(length, dtype=np.int64)
        start, state = 0, 0
        while start < length:
            stop = min(length, start + rng.integers(48, 145))
            regime[start:stop] = state
            start, state = stop, (state + rng.integers(1, 3)) % 3
        slow = np.zeros(length)
        fast = np.zeros(length)
        innovations = rng.normal(size=(length, 2))
        for t in range(1, length):
            slow[t] = .985 * slow[t - 1] + np.sqrt(1 - .985**2) * innovations[t, 0]
            fast[t] = .45 * fast[t - 1] + np.sqrt(1 - .45**2) * innovations[t, 1]
        phase = np.cumsum(np.array([.075, .17, .28])[regime])
        osc = np.sin(phase) * np.array([.7, 1., 1.3])[regime]
        latent = np.stack([slow, osc, fast], axis=-1)
        mixing = rng.uniform(.35, 1.2, (3, channels)) * rng.choice([-1, 1], (3, channels))
        drive = latent @ mixing
        drive[:, ::3] += .5 * np.tanh(slow[:, None] * osc[:, None])
        drive[:, 1::3] += .35 * fast[:, None] * osc[:, None]

        adj_by_regime = np.zeros((3, channels, channels), dtype=bool)
        lag_by_regime = rng.integers(0, 9, (3, channels, channels), dtype=np.int16)
        for r in range(3):
            for receiver in range(channels):
                others = np.delete(np.arange(channels), receiver)
                adj_by_regime[r, receiver, rng.choice(others, min(3, channels - 1),
                                                      replace=False)] = True
        adj = adj_by_regime[regime]
        lags = lag_by_regime[regime]
        decoupled = np.zeros((length, channels), dtype=bool)
        sensors = rng.choice(channels, max(1, channels // 4), replace=False)
        for start in range(24, length, 173):
            decoupled[start:start + 28, rng.choice(sensors)] = True
        adj &= ~(decoupled[:, :, None] | decoupled[:, None, :])
        times = np.arange(length)[:, None, None]
        source = np.arange(channels)[None, None, :]
        kernel = (.6 * drive[np.maximum(times - lags, 0), source]
                  + .25 * drive[np.maximum(times - lags - 3, 0), source]
                  - .15 * drive[np.maximum(times - lags - 8, 0), source])
        x = drive + .65 * (kernel * adj).sum(-1)
        x += rng.normal(size=x.shape) * np.where(decoupled, 1.1, .08)
        self.values = torch.as_tensor(x, dtype=torch.float32)
        self.meta = dict(zip(("s_slow", "s_osc", "s_fast"),
                             torch.as_tensor(latent.T.copy(), dtype=torch.float32)))
        self.meta.update(regime=torch.from_numpy(regime), lags=torch.from_numpy(lags),
                         adj=torch.from_numpy(adj))
        self.seq_len, self.pred_len = seq_len, pred_len
        lo, hi = chronological_bounds(length, split)
        self.starts = range(lo, hi - seq_len - pred_len + 1, stride)
        if not self.starts:
            raise ValueError(f"{split} split is shorter than the requested window")

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, index):
        start = self.starts[index]
        end = start + self.seq_len
        meta = {key: value[start:end] for key, value in self.meta.items()}
        if self.pred_len:
            meta["future"] = self.values[end:end + self.pred_len]
        return self.values[start:end], meta
