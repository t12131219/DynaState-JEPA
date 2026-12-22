"""Unit tests for Phase M0 (symmetric UEA FT gradients, Track A/D fixes) and Phase M1 (DynaState-JEPA v2.0-alpha)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarking.adapters import build_adapter

SMALL_CFG = {
    "n_slots": 4,
    "d_model": 32,
    "d_slow": 12,
    "d_fast": 20,
    "d_pred": 16,
    "n_heads": 2,
    "top_k": 2,
    "lag_window": 2,
}


@pytest.mark.parametrize("model_name", ["dynastate_v2_0", "dynastate_v1_9", "dynastate_v1_6", "dynastate_v1_5", "shufflemtm", "ts2vec", "tsjepa", "tfc"])
def test_m0_encode_for_classification_propagates_backbone_gradients(model_name):
    """Phase M0 gate: every SSL adapter must propagate real non-zero gradients to its online backbone during UEA FT."""
    cfg = SMALL_CFG if model_name.startswith("dynastate") else {}
    adapter = build_adapter(model_name, num_channels=4, context_len=48, config=cfg, seed=42)
    adapter.train_mode()
    x = torch.randn(3, 48, 4)
    g = adapter.encode_for_classification(x)
    assert g.ndim == 2 and g.size(0) == 3
    assert g.requires_grad, f"{model_name}.encode_for_classification must be differentiable!"
    loss = g.pow(2).mean()
    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in adapter.backbone_parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0, f"{model_name} received zero backbone gradients!"


def test_m1_v20_pruned_pure_jepa_architecture_and_losses():
    """v2.0-alpha must prune v1.7-v1.9 bloat, stay 100% pure JEPA (use_recon=False), and run backward cleanly."""
    adapter = build_adapter("dynastate_v2_0", num_channels=6, context_len=96, config=SMALL_CFG, seed=42)
    m = adapter.model
    assert m.v20_mode is True
    assert m.v16_mode is True
    assert m.v17_mode is False and m.v18_mode is False and m.v19_mode is False
    assert m.use_recon is False and m.recon is None
    # Pruned bloat must NOT exist on v2.0 encoder
    assert not hasattr(m.encoder, "star")
    assert not hasattr(m.encoder, "sls")
    assert not hasattr(m.encoder, "prototype_head")
    assert not hasattr(m, "idempotent_loss")
    # High-ROI kept dynamics + Phase M2 upgrades MUST exist
    assert hasattr(m.encoder, "diff_patch_proj")
    assert hasattr(m.encoder, "micro_tcn")
    assert hasattr(m.encoder, "state_mix_gate")
    assert m.encoder.revin.scale_floor == pytest.approx(0.05)
    assert m.encoder.raw_patch_gate.mean().item() == pytest.approx(0.5)
    assert m.predictor.koopman_prior is True
    assert all(not layer.tri_region_moe for layer in m.encoder.stage2)

    x = torch.randn(4, 96, 6)
    losses, _ = m.forward_pretrain(x, progress=0.5)
    assert float(losses["recon_loss"]) == 0.0
    assert "disp_loss" in losses and torch.isfinite(losses["disp_loss"])
    assert "moe_loss" not in losses and "proto_loss" not in losses and "idem_loss" not in losses
    losses["loss"].backward()
    # Both decoupled gates must receive non-zero JEPA pretrain gradients!
    assert m.encoder.cross_mix_gate.grad is not None and m.encoder.cross_mix_gate.grad.abs().sum() > 0
    assert m.encoder.state_mix_gate.grad is not None and m.encoder.state_mix_gate.grad.abs().sum() > 0
    m.update_ema(0.99)


def test_m2_v20_soft_floor_revin_and_pure_target_mode():
    """Soft-floor RevIN suppresses flat-channel noise spikes while staying exactly invertible;
    target_mode=True keeps zero stat_proj shortcut (preserving high rank)."""
    from dynastate_jepa.models.layers import RevIN

    revin_m2 = RevIN(scale_floor=0.1)
    revin_legacy = RevIN(scale_floor=0.0)
    # Near-flat binary channel with tiny 1e-3 jitter on one sample
    x = torch.zeros(2, 96, 3)
    x[:, 10, 0] = 1e-3
    x[:, :, 1] = torch.randn(2, 96)
    x[:, :, 2] = 2.5  # constant offset channel
    z_m2, stats_m2 = revin_m2(x)
    z_leg, _ = revin_legacy(x)
    assert z_m2[:, :, 0].abs().max() < z_leg[:, :, 0].abs().max() * 0.1
    assert torch.allclose(RevIN.inverse(z_m2, stats_m2), x, atol=1e-5)

    # Pure target_mode must not depend on stat_proj weights
    adapter = build_adapter("dynastate_v2_0", num_channels=4, context_len=96, config=SMALL_CFG, seed=42)
    m = adapter.model.eval()
    with torch.no_grad():
        x_in = torch.randn(2, 96, 4)
        rep1 = m.target_encoder(x_in, target_mode=True, graphs=False)
        m.target_encoder.stat_proj.weight.add_(5.0)
        rep2 = m.target_encoder(x_in, target_mode=True, graphs=False)
        assert torch.allclose(rep1["z_slow"], rep2["z_slow"], atol=1e-6)
        # Pure CI encode_for_forecast must output P * d_model (zero z_slow/stat_proj shortcut)
        feats, _ = adapter.encode_for_forecast(x_in)
        p = 96 // m.patch_len
        assert feats.shape == (2, 4, p * SMALL_CFG["d_model"])


def test_m1_v20_adaptive_patch_len():
    assert build_adapter("dynastate_v2_0", 4, 96, SMALL_CFG).model.patch_len == 4
    assert build_adapter("dynastate_v2_0", 4, 144, SMALL_CFG).model.patch_len == 4
    assert build_adapter("dynastate_v2_0", 4, 156, SMALL_CFG).model.patch_len == 4
    assert build_adapter("dynastate_v2_0", 4, 312, SMALL_CFG).model.patch_len == 8
    assert build_adapter("dynastate_v2_0", 4, 336, SMALL_CFG).model.patch_len == 12
    assert build_adapter("dynastate_v2_0", 4, 384, SMALL_CFG).model.patch_len == 12


@torch.no_grad()
def test_m1_v20_compact_permutation_invariant_global_repr_and_in_dist_ad():
    adapter = build_adapter("dynastate_v2_0", 3, 96, SMALL_CFG, seed=42)
    # Expected dim: (2*n_slots + 3)*d_slow + 4*d_fast + d_model + 4
    expected_dim = (2 * SMALL_CFG["n_slots"] + 3) * SMALL_CFG["d_slow"] + 4 * SMALL_CFG["d_fast"] + SMALL_CFG["d_model"] + 4
    for c in (1, 3, 12, 40):
        x = torch.randn(2, 96, c)
        perm = torch.randperm(c)
        out1 = adapter.encode(x, visible_idx=None)
        out2 = adapter.encode(x[..., perm], visible_idx=None)
        assert out1["global_repr"].shape == (2, expected_dim)
        assert torch.allclose(out1["global_repr"], out2["global_repr"], atol=1e-4, rtol=1e-4)

        ad1 = adapter.latent_anomaly_score(x)
        ad2 = adapter.latent_anomaly_score(x[..., perm])
        assert ad1.shape == (2, 96, c) and torch.isfinite(ad1).all()
        assert torch.allclose(ad1[..., perm], ad2, atol=1e-4, rtol=1e-4)


def test_m3_v20_ablation_flags_toggle_cleanly():
    """All 6 Phase M3 leave-one-out ablation overrides must build and run backward cleanly."""
    from benchmarking.run_v20_ablation import ABLATION_VARIANTS

    x = torch.randn(3, 48, 6)
    for var in ABLATION_VARIANTS:
        cfg = dict(SMALL_CFG)
        cfg.update(var["overrides"])
        adapter = build_adapter("dynastate_v2_0", num_channels=6, context_len=48, config=cfg, seed=42)
        losses, _ = adapter.model.forward_pretrain(x, progress=0.5)
        assert torch.isfinite(losses["loss"]), f"Non-finite loss for ablation {var['id']}"
        losses["loss"].backward()
        g_ft = adapter.encode_for_classification(x)
        assert g_ft.ndim == 2 and g_ft.requires_grad and torch.isfinite(g_ft).all()
