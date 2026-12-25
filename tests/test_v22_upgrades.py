"""Unit & contract tests for DynaState-JEPA v2.2 (Direction 1 MTSAD + Direction 2 UEA)."""

from __future__ import annotations

import torch

from benchmarking.adapters import build_adapter
from dynastate_jepa.models.lag_graph import SparseLagGraphAttention
from dynastate_jepa.models.layers import LocalDWConvGate, RevIN


def test_hybrid_revin_invertibility_and_dc_preservation() -> None:
    revin = RevIN(scale_floor=0.05, gate_tau=0.07, flat_floor=0.50)
    # Channel 0: flat normal 0.0; Channel 1: stuck-high fault +3.0; Channel 2: dynamic drifting wave
    t = torch.linspace(0, 12, 96)
    ch0 = torch.zeros(1, 96, 1)
    ch1 = torch.full((1, 96, 1), 3.0)
    ch2 = (torch.sin(t) + 5.0).view(1, 96, 1)  # std ~0.71, large mean shift +5.0
    x = torch.cat((ch0, ch1, ch2), dim=-1)

    x_norm, stats = revin(x)
    x_rec = RevIN.inverse(x_norm, stats)
    assert torch.allclose(x_rec, x, atol=1e-5), "HybridRevIN must be 100% linearly invertible"

    # Flat stuck-high channel (+3.0) must stay sharply separated from normal flat channel (0.0)
    assert x_norm[0, :, 0].abs().max().item() < 1e-6
    assert x_norm[0, :, 1].mean().item() > 5.0, "Flat DC shift must be preserved in HybridRevIN"
    # High-variance continuous channel must remove >99% of the +5.0 mean shift
    assert abs(x_norm[0, :, 2].mean().item()) < 0.05


def test_local_dw_conv_gate_mask_isolation_and_zero_init() -> None:
    torch.manual_seed(0)
    gate = LocalDWConvGate(d_model=32)
    x1 = torch.randn(2, 12, 32)
    x2 = x1.clone()
    vis = torch.ones(2, 12, dtype=torch.bool)
    vis[:, 4:7] = False
    x2[:, 4:7] = 999.0  # corrupt hidden patches drastically

    # At init, res_scale=0 -> exact identity
    y_init = gate(x1, vis)
    assert torch.allclose(y_init, x1, atol=1e-6)

    # With non-zero res_scale, corrupting hidden patches must NOT leak into visible patches
    with torch.no_grad():
        gate.res_scale.fill_(0.5)
    y1 = gate(x1, vis)
    y2 = gate(x2, vis)
    assert torch.allclose(y1[vis], y2[vis], atol=1e-5), "Hidden patches leaked into visible patches!"


def test_lag_graph_keeps_active_stuck_sensors_in_v22() -> None:
    attn = SparseLagGraphAttention(
        d_model=32, seq_len=48, top_k=2, lag_window=2,
        patch_len=4, dual_band_spectra=True, keep_active_constants=True,
    )
    # ch0: dead zero; ch1: stuck-high +2.0; ch2: oscillating
    raw = torch.zeros(1, 48, 3)
    raw[:, :, 1] = 2.0
    raw[:, :, 2] = torch.sin(torch.linspace(0, 6, 48))
    sv = torch.ones(1, 48, 3, dtype=torch.bool)
    src = torch.ones(1, 12, 3, dtype=torch.bool)
    kept = attn._exclude_constant_sources(raw, sv, src, p=12)
    assert not kept[0, -1, 0].item(), "Dead all-zero channel should stay excluded"
    assert kept[0, -1, 1].item(), "Active stuck-high sensor must remain eligible in v2.2"
    assert kept[0, -1, 2].item(), "Oscillating sensor must remain eligible"


def test_v22_adapter_contract_perm_invariance_gradients_and_dual_axis_ad() -> None:
    torch.manual_seed(42)
    adapter = build_adapter("dynastate_v2_2", num_channels=8, context_len=96, seed=42)
    assert adapter.model.use_recon is False, "v2.2 must remain 100% pure JEPA (use_recon=False)"
    assert adapter.model.v22_mode is True
    n_params = sum(p.numel() for p in adapter.model.parameters())
    assert 1_550_000 <= n_params <= 1_950_000, f"Unexpected v2.2 param count: {n_params}"

    x = torch.randn(2, 96, 8)
    # 1. Exact channel-permutation invariance of global_repr
    perm = torch.tensor([3, 7, 0, 5, 2, 6, 1, 4])
    g1 = adapter.encode(x)["global_repr"]
    g2 = adapter.encode(x[:, :, perm])["global_repr"]
    assert torch.allclose(g1, g2, atol=1e-4), "global_repr must remain channel-permutation-invariant!"

    # 2. Pure-neural Equal-Readout mode works cleanly
    adapter.config["include_scale_summary"] = False
    g_pn = adapter.encode(x)["global_repr"]
    adapter.config["include_scale_summary"] = True
    assert g_pn.shape[-1] == g1.shape[-1] - 4

    # 3. True backbone gradient propagation for UEA E2E fine-tuning
    adapter.train_mode()
    adapter.model.zero_grad(set_to_none=True)
    g_cls = adapter.encode_for_classification(x)
    g_cls.square().mean().backward()
    grad_norm = sum(p.grad.abs().sum().item() for p in adapter.backbone_parameters() if p.grad is not None)
    assert grad_norm > 0.0

    # 4. Dual-axis pure-JEPA anomaly score is finite, non-negative, and matches [B, L, C]
    score = adapter.latent_anomaly_score(x)
    assert score.shape == x.shape
    assert torch.isfinite(score).all()
    assert (score >= 0).all()

    # 5. Pretrain forward + backward works cleanly
    losses, _ = adapter.model.forward_pretrain(x, progress=0.5)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
