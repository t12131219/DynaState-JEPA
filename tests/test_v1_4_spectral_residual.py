"""Unit tests for DynaState-JEPA v1.4 SpectralPeriodicResidual & Adaptive Cross-Mix."""

from __future__ import annotations

import pytest
import torch

from dynastate_jepa.models.dynastate import DynaStateJEPA
from dynastate_jepa.models.layers import SpectralPeriodicResidual


def test_spectral_periodic_residual_identity_init_and_masking() -> None:
    torch.manual_seed(0)
    layer = SpectralPeriodicResidual(d_model=64, num_patches=28)
    x = torch.randn(6, 28, 64)
    vis = torch.ones(6, 28, dtype=torch.bool)
    vis[:, -4:] = False

    # Zero-initialized res_scale guarantees exact identity at init
    y = layer(x, vis)
    assert torch.allclose(y, x, atol=1e-6)

    # Non-zero res_scale produces finite residual and zero leakage from masked tokens
    with torch.no_grad():
        layer.res_scale.fill_(0.5)
    x2 = x.clone()
    x2[:, -4:, :] += 100.0
    y1 = layer(x, vis)
    y2 = layer(x2, vis)
    assert torch.isfinite(y1).all()
    assert torch.allclose(y1[:, :-4, :], y2[:, :-4, :], atol=1e-5)


def test_v1_4_model_backward_and_zero_hidden_channel_leakage() -> None:
    torch.manual_seed(1)
    model = DynaStateJEPA(
        seq_len=336,
        patch_len=12,
        d_model=64,
        d_slow=24,
        d_fast=40,
        d_pred=32,
        n_heads=4,
        top_k=4,
        lag_window=3,
        n_slots=4,
        use_freq_residual=True,
    )
    x1 = torch.randn(2, 336, 8)
    x2 = x1.clone()
    x2[:, :, 6:] += 50.0  # perturb hidden channels

    visible = torch.ones(2, 8, 28, dtype=torch.bool)
    visible[:, 6:, :] = False
    model.eval()
    with torch.no_grad():
        rep1 = model.encode(x1, visible=visible, graphs=False)
        rep2 = model.encode(x2, visible=visible, graphs=False)
    assert torch.allclose(rep1["S_L3_slots"], rep2["S_L3_slots"], atol=1e-5)
    assert torch.allclose(rep1["S_global_slots"], rep2["S_global_slots"], atol=1e-5)

    # Pretraining backward pass updates SpectralPeriodicResidual & cross_mix_gate
    model.train()
    losses, _ = model.forward_pretrain(x1, return_graph=False)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert model.encoder.freq_residual.res_scale.grad is not None
    assert model.encoder.cross_mix_gate.grad is not None
    assert model.encoder.raw_patch_proj.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_v1_4_cuda_fp16_and_862_channels_smoke() -> None:
    torch.manual_seed(2)
    device = torch.device("cuda")
    model = DynaStateJEPA(
        seq_len=336,
        patch_len=12,
        d_model=128,
        d_slow=48,
        d_fast=80,
        d_pred=64,
        n_heads=4,
        top_k=4,
        lag_window=3,
        n_slots=4,
        use_freq_residual=True,
    ).to(device)
    x = torch.randn(1, 336, 862, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        rep = model.encode(x, graphs=False)
    assert torch.isfinite(rep["h_L2"]).all()
    assert torch.isfinite(rep["S_L3_slots"]).all()
