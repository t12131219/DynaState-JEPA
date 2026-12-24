"""Unit tests for B1 (v2.1 ablation) and B3 (TimeSiam ICML'24 + PatchTST/iTransformer Sup.)."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from benchmarking.adapters import build_adapter
from dynastate_jepa.eval.downstream import PatchTSTSup, iTransformerSup


def test_timesiam_adapter_contract_param_parity_and_native_ad():
    cfg = {
        "patch_len": "auto",
        "d_model": 192,
        "n_heads": 4,
        "e_layers": 3,
        "d_layers": 1,
        "d_ff": 384,
        "num_lineages": 4,
        "mask_ratio": 0.4,
        "max_train_channels": 64,
        "chunk_size": 64,
    }
    adapter = build_adapter("timesiam", num_channels=7, context_len=336, config=cfg, seed=42)
    n_params = adapter.count_parameters()
    # Parameter parity with DynaState v2.1 (1.77M) and ShuffleMTM (1.63M)
    assert 1_000_000 <= n_params <= 2_300_000, f"Unexpected TimeSiam params: {n_params}"

    x = torch.randn(4, 336, 7)
    loader = DataLoader(TensorDataset(x, torch.zeros(4, 96, 7)), batch_size=2)
    stats = adapter.pretrain(loader, loader, steps=2, device=torch.device("cpu"), lr=3e-4)
    assert stats["final_loss"] is not None

    # Forecast readout
    feat, (mu, sd) = adapter.encode_for_forecast(x)
    assert feat.shape[:2] == (4, 7)
    assert mu.shape == (4, 1, 7) and sd.shape == (4, 1, 7)

    # Classification gradient propagation
    g = adapter.encode_for_classification(x)
    g.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in adapter.backbone_parameters())

    # Native zero-head anomaly score
    score = adapter.latent_anomaly_score(x)
    assert score.shape == (4, 336, 7)
    assert torch.isfinite(score).all()


def test_timesiam_adaptive_patch_short_sequence():
    adapter = build_adapter("timesiam", num_channels=5, context_len=96, config={"patch_len": "auto"}, seed=42)
    assert adapter.model.patch_len == 4
    x = torch.randn(2, 96, 5)
    loss = adapter.pretrain_step(x, step=0, total_steps=10)
    assert torch.isfinite(loss)
    score = adapter.latent_anomaly_score(x)
    assert score.shape == (2, 96, 5)


def test_supervised_sota_patchtst_and_itransformer():
    x = torch.randn(4, 336, 12)
    for cls in (PatchTSTSup, iTransformerSup):
        m = cls(seq_len=336, pred_len=96, channels=12)
        y = m(x)
        assert y.shape == (4, 96, 12)
        assert torch.isfinite(y).all()
        y.square().mean().backward()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m.parameters())
