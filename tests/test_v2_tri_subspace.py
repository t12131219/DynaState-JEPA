"""Unit & CUDA integration tests for DynaState-JEPA v2.0 Tri-Subspace architecture & Track E/F."""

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
    evaluate_track_e_classification,
)
from dynastate_jepa.models.dynastate_v2 import DynaStateJEPAv2


def test_v2_permutation_equivariance_and_zero_hidden_leakage() -> None:
    torch.manual_seed(0)
    model = DynaStateJEPAv2(seq_len=336, patch_len=12, d_model=64, d_slow=24, d_fast=40, d_pred=32, d_micro=32, n_heads=4, n_layers=2)
    model.eval()
    x = torch.randn(2, 336, 8)
    perm = torch.tensor([5, 1, 7, 0, 4, 2, 6, 3])
    inv = torch.argsort(perm)
    with torch.no_grad():
        r1 = model.encode(x, graphs=False)
        r2 = model.encode(x[:, :, perm], graphs=False)
    # Exact permutation equivariance on h_L2 and invariance on global_repr!
    assert torch.allclose(r1["h_L2"], r2["h_L2"][:, inv], atol=1e-4)
    assert torch.allclose(r1["global_repr"], r2["global_repr"], atol=1e-4)

    # Zero hidden-channel leakage
    x_pert = x.clone()
    x_pert[:, :, 6:] += 50.0
    vis = torch.ones(2, 8, 28, dtype=torch.bool)
    vis[:, 6:, :] = False
    with torch.no_grad():
        ra = model.encode(x, visible=vis, graphs=False)
        rb = model.encode(x_pert, visible=vis, graphs=False)
    assert torch.allclose(ra["global_repr"], rb["global_repr"], atol=1e-4)


def test_v2_pretrain_all_losses_and_backward() -> None:
    torch.manual_seed(1)
    model = DynaStateJEPAv2(seq_len=336, patch_len=12, d_model=64, d_slow=24, d_fast=40, d_pred=32, d_micro=32, n_heads=4, n_layers=2)
    x = torch.randn(4, 336, 10)
    losses = model.forward_pretrain(x)
    for k, v in losses.items():
        assert torch.isfinite(v), f"Non-finite {k}"
    losses["loss"].backward()
    assert model.lag_graph.cross_gate.bias.grad is not None
    assert model.stem.linear_patch.weight.grad is not None
    assert model.micro_tcn.in_proj.weight.grad is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_v2_cuda_fp16_pretrain_and_tri_task_tracks_smoke() -> None:
    device = torch.device("cuda")
    adapter = build_adapter("dynastate_v2", num_channels=12, context_len=336, seed=42)
    x = torch.randn(4, 336, 12)
    pre = adapter.pretrain([(x, torch.zeros(4, 1, 12))], None, steps=2, device=device)
    assert torch.isfinite(torch.tensor(pre["final_loss"]))
    assert pre["peak_vram_mb"] > 0.0

    # Track C Blackout + Track D-1 Relational AD + Track F Std MTSAD + Track D-2 Causal do()
    tc = evaluate_track_c_blackout(adapter, "synthetic", device, context_len=336, quick=True)
    assert "blackout_30pct" in tc
    td = evaluate_track_d_relational_anomaly(adapter, "synthetic", device, context_len=336, quick=True)
    assert "total_auroc" in td and "std_mtsad_auroc" in td and "graph_break_auroc" in td
    cf = evaluate_track_d_counterfactual_do(adapter, device, context_len=336, quick=True)
    assert "causal_discrimination_ratio" in cf

    # Track E Real-World Classification on weather
    adapter_w = build_adapter("dynastate_v2", num_channels=21, context_len=336, seed=42)
    te = evaluate_track_e_classification(adapter_w, "weather", device, context_len=336, quick=True)
    assert "accuracy" in te and "macro_f1" in te
