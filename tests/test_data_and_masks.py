import numpy as np
import pandas as pd
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from dynastate_jepa.data.csv_dataset import MultivariateCSVDataset
from dynastate_jepa.data.synthetic import SyntheticLagRegimeDataset
from dynastate_jepa.losses.objectives import MaskGenerator


def test_synthetic_ground_truth_and_timescales():
    dataset = SyntheticLagRegimeDataset(length=3000, seq_len=128, seed=5)
    x, meta = dataset[0]
    assert x.shape == (128, 12)
    assert set(meta) == {"s_slow", "s_osc", "s_fast", "regime", "lags", "adj"}
    assert meta["lags"].shape == meta["adj"].shape == (128, 12, 12)
    assert meta["lags"].min() >= 0 and meta["lags"].max() <= 8
    assert not meta["adj"].diagonal(dim1=-1, dim2=-2).any()
    assert meta["adj"].sum(-1).max() == 3 and (meta["adj"].sum(-1) == 0).any()
    assert dataset.meta["regime"].unique().tolist() == [0, 1, 2]

    def decay_rate(state):
        return -np.log(np.corrcoef(state[:-1], state[1:])[0, 1])

    assert decay_rate(dataset.meta["s_fast"]) > 5 * decay_rate(dataset.meta["s_slow"])
    torch.testing.assert_close(x, SyntheticLagRegimeDataset(length=3000, seed=5)[0][0])


def test_csv_train_only_scaling_and_windows(tmp_path):
    path = tmp_path / "series.csv"
    pd.DataFrame({"date": pd.date_range("2020-01-01", periods=100),
                  "x": np.arange(100), "y": np.arange(100) ** 2}).to_csv(path, index=False)
    train, val, test = (MultivariateCSVDataset(path, seq_len=4, pred_len=2, split=split)
                        for split in ("train", "val", "test"))
    assert train.columns == ["x", "y"]
    assert [len(d) for d in (train, val, test)] == [65, 5, 15]
    assert train.scaler.mean_[0] == val.scaler.mean_[0] == test.scaler.mean_[0] == 34.5
    assert train.values.mean(0).abs().max() < 1e-6
    x, y = test[0]
    assert x.shape == (4, 2) and y.shape == (2, 2)
    np.testing.assert_allclose(test.scaler.inverse_transform(torch.cat((x, y)))[:, 0], np.arange(80, 86))
    assert isinstance(train.loader(4).sampler, RandomSampler)
    sequential = MultivariateCSVDataset(path, 4, 2, sequential_batch=True)
    assert isinstance(sequential.loader(4).sampler, SequentialSampler)
    torch.testing.assert_close(next(iter(sequential.loader(4)))[0][0], train[0][0])


def test_mixed_masks_and_double_cross():
    masks = MaskGenerator(p_ch=0)(128, 16, 12, generator=torch.Generator().manual_seed(8))
    visible, target, kind = (masks[k] for k in ("visible", "target", "kind"))
    assert kind.unique().tolist() == [0, 1, 2]
    assert masks["short_horizon"] == 1 and masks["long_horizon"] == 4
    assert not (visible & target).any() and target.flatten(1).any(-1).all()
    for vis, tgt, mode in zip(visible, target, kind):
        if mode == 0:
            assert tgt.any(-1).sum() == 1 and tgt.any(0).all()
        elif mode == 1:
            assert tgt.any(-1).all() and tgt.any(0).sum() <= 4
        else:
            assert tgt.any(-1).sum() == 1
            assert not vis[tgt.any(-1)].any()
            assert not vis[:, tgt.any(0)].any()
    dropout = MaskGenerator(p_ch=.15)(128, 16, 12, generator=torch.Generator().manual_seed(8))
    assert dropout["visible"].sum() < visible.sum()
    assert dropout["visible"].flatten(1).any(-1).all()
    no_gamma = MaskGenerator(gamma=False)(128, 16, 12)
    assert no_gamma["kind"].max() == 1
    assert MaskGenerator()(3, 2, 1)["visible"].any(-1).all()
