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
    # High-ROI kept dynamics MUST exist
    assert hasattr(m.encoder, "diff_patch_proj")
    assert hasattr(m.encoder, "micro_tcn")
    assert m.predictor.koopman_prior is True
    assert all(not layer.tri_region_moe for layer in m.encoder.stage2)

    x = torch.randn(4, 96, 6)
    losses, _ = m.forward_pretrain(x, progress=0.5)
    assert float(losses["recon_loss"]) == 0.0
    assert "disp_loss" in losses and torch.isfinite(losses["disp_loss"])
    assert "moe_loss" not in losses and "proto_loss" not in losses and "idem_loss" not in losses
    losses["loss"].backward()
    m.update_ema(0.99)


def test_m1_v20_adaptive_patch_len():
    assert build_adapter("dynastate_v2_0", 4, 96, SMALL_CFG).model.patch_len == 6
    assert build_adapter("dynastate_v2_0", 4, 144, SMALL_CFG).model.patch_len == 6
    assert build_adapter("dynastate_v2_0", 4, 156, SMALL_CFG).model.patch_len == 6
    assert build_adapter("dynastate_v2_0", 4, 336, SMALL_CFG).model.patch_len == 12


@torch.no_grad()
def test_m1_v20_compact_permutation_invariant_global_repr_and_in_dist_ad():
    adapter = build_adapter("dynastate_v2_0", 3, 96, SMALL_CFG, seed=42)
    # Expected dim: (2*n_slots + 2)*d_slow + 3*d_fast + 4
    expected_dim = (2 * SMALL_CFG["n_slots"] + 2) * SMALL_CFG["d_slow"] + 3 * SMALL_CFG["d_fast"] + 4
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
