"""Unit tests for DynaState-JEPA v1.5 optimizations & Stage 2 World-Model Moat suites (Track C & D)."""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (_PROJECT_ROOT / "src", _PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pytest
import torch

from benchmarking.adapters import build_adapter
from benchmarking.world_model_moat import (
    evaluate_track_c_blackout,
    evaluate_track_d_counterfactual_do,
    evaluate_track_d_relational_anomaly,
)
from dynastate_jepa.losses.objectives import MaskGenerator
from dynastate_jepa.models.dynastate import DynaStateJEPA


def test_v15_proportional_mask_fixes_single_channel_starvation() -> None:
    gen = MaskGenerator(proportional_mask=True, suffix_prob=0.5)
    masks = gen(batch=16, patches=28, channels=100, device=torch.device("cpu"))
    # In alpha mode (kind==0), 25 channels should be targeted, not 1!
    alpha = masks["kind"] == 0
    if alpha.any():
        ch_targeted = masks["target"][alpha].any(dim=-1).sum(dim=-1)
        assert (ch_targeted == 25).all()


def test_v15_permutation_equivariance_and_zero_leakage() -> None:
    torch.manual_seed(0)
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
        v15_mode=True,
    )
    model.eval()
    x = torch.randn(2, 336, 8)
    perm = torch.tensor([3, 0, 7, 2, 5, 1, 6, 4])
    inv_perm = torch.argsort(perm)
    with torch.no_grad():
        rep = model.encode(x, graphs=False)
        rep_p = model.encode(x[:, :, perm], graphs=False)
        pos = torch.arange(24, 28)
        pred = model.predict(rep, pos)
        pred_p = model.predict(rep_p, pos)
    # Exact permutation equivariance of both encoder and predictor!
    assert torch.allclose(pred, pred_p[:, inv_perm], atol=1e-4)

    # Zero hidden-channel leakage
    x2 = x.clone()
    x2[:, :, 6:] += 50.0
    vis = torch.ones(2, 8, 28, dtype=torch.bool)
    vis[:, 6:, :] = False
    with torch.no_grad():
        r1 = model.encode(x, visible=vis, graphs=False)
        r2 = model.encode(x2, visible=vis, graphs=False)
    assert torch.allclose(r1["S_L3_slots"], r2["S_L3_slots"], atol=1e-5)


def test_v15_pretrain_backward_and_slot_ortho_loss() -> None:
    torch.manual_seed(1)
    model = DynaStateJEPA(
        seq_len=336, patch_len=12, d_model=64, d_slow=24, d_fast=40,
        d_pred=32, n_heads=4, top_k=4, lag_window=3, n_slots=4, v15_mode=True,
    )
    x = torch.randn(3, 336, 12)
    losses, _ = model.forward_pretrain(x, return_graph=False)
    assert torch.isfinite(losses["loss"])
    assert losses["slot_ortho_loss"].item() >= 0.0
    losses["loss"].backward()
    assert model.encoder.freq_residual.res_scale.grad is not None
    assert model.encoder.raw_patch_gate.grad is not None


def test_stage2_moat_tracks_quick_smoke() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = build_adapter("dynastate_v1_5", num_channels=12, context_len=336, seed=42)
    adapter.to(device).eval()

    tc = evaluate_track_c_blackout(adapter, "synthetic", device, context_len=336, quick=True)
    assert "blackout_30pct" in tc and "blackout_50pct" in tc
    assert torch.isfinite(torch.tensor(tc["blackout_30pct"]["mse"]))

    td_anom = evaluate_track_d_relational_anomaly(adapter, "synthetic", device, context_len=336, quick=True)
    assert "total_auroc" in td_anom and "graph_break_auroc" in td_anom

    td_cf = evaluate_track_d_counterfactual_do(adapter, device, context_len=336, quick=True)
    assert td_cf["descendant_response"] >= 0.0
    assert "causal_discrimination_ratio" in td_cf
