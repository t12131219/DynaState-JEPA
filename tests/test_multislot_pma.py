"""Dedicated regression tests for v1.3 Multi-Slot Soft Subsystem PMA."""

import torch

from dynastate_jepa.eval.diagnostics import dashboard
from dynastate_jepa.models.dynastate import DynaStateJEPA
from dynastate_jepa.models.layers import AttentivePMA


def test_multislot_pma_shapes_masks_and_diversity():
    torch.manual_seed(0)
    pma = AttentivePMA(width=48, n_slots=4)
    # Four distinct channel clusters in input space.
    centers = torch.randn(4, 48) * 2.0
    x = centers.repeat_interleave(4, dim=0).unsqueeze(0).expand(2, -1, -1) + 0.1 * torch.randn(2, 16, 48)
    mask = torch.ones(2, 16, dtype=torch.bool)
    mask[:, -4:] = False
    slots, weights = pma(x, mask, return_slots=True)
    assert slots.shape == (2, 4, 48)
    assert weights.shape == (2, 4, 16)
    assert torch.all(weights[:, :, -4:] == 0)
    # Competitive slot assignment prevents slots from collapsing to identical copies.
    normed = torch.nn.functional.normalize(slots, dim=-1)
    sim = (normed @ normed.transpose(-1, -2)).abs()
    off_diag = ~torch.eye(4, dtype=torch.bool)
    assert sim[:, off_diag].mean().item() < 0.85


def test_multislot_personalized_broadcast_has_no_hidden_channel_leakage():
    torch.manual_seed(1)
    model = DynaStateJEPA(seq_len=32, patch_len=4, d_model=64, d_slow=24, d_fast=40,
                          d_pred=32, n_heads=4, top_k=3, lag_window=2, n_slots=4)
    model.eval()
    x1 = torch.randn(2, 32, 6)
    x2 = x1.clone()
    x2[:, :, -2:] = torch.randn(2, 32, 2) * 50.0
    visible = torch.ones(2, 6, 8, dtype=torch.bool)
    visible[:, -2:] = False
    with torch.no_grad():
        r1 = model.encode(x1, visible, graphs=False)
        r2 = model.encode(x2, visible, graphs=False)
        assert torch.allclose(r1["S_L3_slots"], r2["S_L3_slots"], atol=1e-5)
        assert torch.allclose(r1["S_global_slots"], r2["S_global_slots"], atol=1e-5)
        p1 = model.predict(r1, torch.arange(4, 8))
        p2 = model.predict(r2, torch.arange(4, 8))
        assert torch.allclose(p1, p2, atol=1e-5)


def test_multislot_dashboard_reports_diversity_and_runs_backward():
    torch.manual_seed(2)
    model = DynaStateJEPA(seq_len=32, patch_len=4, d_model=64, d_slow=24, d_fast=40,
                          d_pred=32, n_heads=4, top_k=3, lag_window=2, n_slots=4)
    x = torch.randn(4, 32, 8)
    losses, _ = model.forward_pretrain(x, return_graph=False)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
    assert model.encoder.pool.query.grad is not None
    report = dashboard(model, x, losses["pred_loss"])
    assert "slot_mean_abs_cos" in report and report["slot_mean_abs_cos"] is not None
    assert 0.0 <= report["slot_mean_abs_cos"] <= 1.0


def test_multislot_scales_to_862_channels_smoke():
    torch.manual_seed(3)
    model = DynaStateJEPA(seq_len=32, patch_len=8, d_model=64, d_slow=24, d_fast=40,
                          d_pred=32, n_heads=4, top_k=4, lag_window=2, n_slots=16)
    x = torch.randn(1, 32, 862)
    losses, _ = model.forward_pretrain(x, return_graph=False)
    losses["loss"].backward()
    assert torch.isfinite(losses["loss"])
