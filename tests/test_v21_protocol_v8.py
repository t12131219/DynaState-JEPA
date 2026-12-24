"""Unit tests for DynaState-JEPA v2.1 bug fixes and Benchmark Protocol v8 fairness alignment."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from benchmarking.adapters import ADAPTER_REGISTRY, build_adapter
from benchmarking.adapters.base import adaptive_patch_len
from benchmarking.data import build_dataset
from benchmarking.run_anomaly_benchmark import _compute_vus_pr, _f1_at_threshold
from dynastate_jepa.eval.downstream import DLinear
from dynastate_jepa.losses.sigreg import SIGRegLoss
from dynastate_jepa.models.dynastate import DynaStateJEPA


def test_v21_sigreg_effective_batch_calibration():
    torch.manual_seed(0)
    sig = SIGRegLoss(slices=32, half_interval=True, normalize_by_batch=False)
    # 4x duplicated batch (perfectly correlated channels/slots)
    x_base = torch.randn(4, 8, 16)
    x_dup = x_base.repeat(1, 4, 1)  # [4, 32, 16]
    torch.manual_seed(7)
    loss_uncal = sig(x_dup)
    torch.manual_seed(7)
    loss_cal = sig(x_dup, effective_batch=8)
    assert math.isclose(float(loss_uncal) / float(loss_cal), 4.0, rel_tol=1e-4)


def test_v21_model_pure_state_feedback_and_wide_koopman():
    torch.manual_seed(42)
    model = DynaStateJEPA(seq_len=96, patch_len=4, d_model=64, d_slow=24, d_fast=40, d_pred=32,
                          n_heads=4, n_slots=4, v21_mode=True)
    # Wide-band Koopman covers daily frequency pi rad/patch
    omegas = model.predictor.koopman.omega.detach()
    assert float(omegas.min()) >= 0.049
    assert float(omegas.max()) >= math.pi - 1e-3

    # Zero-initialized state feedback preserves exact h_L2 at initialization
    x = torch.randn(4, 96, 6)
    rep = model.encode(x, graphs=False)
    assert torch.allclose(rep["h_out"], rep["h_L2"], atol=1e-6)
    assert "z_slow_pure" in rep

    # Pretraining forward/backward stays finite on small batch (B=4 < 16)
    losses, _ = model.forward_pretrain(x, progress=0.5)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    # Downstream FT gradient flows through state_fb_gate -> state_fb_proj -> AttentivePMA
    model.zero_grad()
    rep2 = model.encode(x, graphs=False)
    rep2["h_out"].square().mean().backward()
    assert model.encoder.state_fb_gate.grad is not None
    assert float(model.encoder.state_fb_gate.grad.abs().sum()) > 0.0


def test_v20_backward_compatibility_preserved():
    torch.manual_seed(42)
    m20 = DynaStateJEPA(seq_len=96, patch_len=4, d_model=64, d_slow=24, d_fast=40, d_pred=32,
                        n_heads=4, n_slots=4, v20_mode=True)
    assert not m20.v21_mode
    assert not hasattr(m20.encoder, "state_fb_gate")
    x = torch.randn(4, 96, 6)
    losses, _ = m20.forward_pretrain(x, progress=0.5)
    assert torch.isfinite(losses["loss"])


def test_dlinear_vanilla_vs_revin_split():
    torch.manual_seed(0)
    x = torch.randn(4, 48, 5) + 10.0
    d_van = DLinear(48, 12, 5, use_revin=False)
    d_rev = DLinear(48, 12, 5, use_revin=True)
    assert d_van.revin is None
    assert d_rev.revin is not None
    assert d_van(x).shape == (4, 12, 5)
    assert d_rev(x).shape == (4, 12, 5)


def test_synthetic_data_seed_decoupled_from_model_seed():
    ds_a = build_dataset("synthetic", "test", context_len=96, horizon=24, stride=8, seed=42, max_windows=16)
    ds_b = build_dataset("synthetic", "test", context_len=96, horizon=24, stride=8, seed=43, max_windows=16)
    ds_c = build_dataset("synthetic", "test", context_len=96, horizon=24, stride=8, seed=44, max_windows=16)
    assert torch.allclose(ds_a[0][0], ds_b[0][0])
    assert torch.allclose(ds_a[0][0], ds_c[0][0])


def test_v8_adapters_random_init_adaptive_patch_and_native_ad():
    assert adaptive_patch_len(96) == 4
    assert adaptive_patch_len(156) == 4
    assert adaptive_patch_len(312) == 8
    assert adaptive_patch_len(336) == 12

    x = torch.randn(4, 96, 7)
    loader = DataLoader(TensorDataset(x), batch_size=4)
    for name in ("dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "tsjepa_random", "shufflemtm", "ts2vec", "tfc"):
        assert name in ADAPTER_REGISTRY
        ad = build_adapter(name, num_channels=7, context_len=96, config={}, seed=42)
        if name.endswith("_random"):
            info = ad.pretrain(loader, None, steps=10, device=torch.device("cpu"))
            assert info["steps"] == 0
        lat_err = ad.latent_anomaly_score(x)
        assert lat_err is not None
        assert lat_err.shape == (4, 96, 7)
        assert torch.isfinite(lat_err).all()
        feat, stats = ad.encode_for_forecast(x)
        assert torch.isfinite(feat).all()
        cls_g = ad.encode_for_classification(x)
        assert cls_g.ndim == 2 and cls_g.size(0) == 4


def test_ts2vec_official_no_revin_default():
    ad = build_adapter("ts2vec", num_channels=5, context_len=96, config={}, seed=42)
    assert ad.use_revin is False
    # Constant channels at different levels must NOT collapse to identical representations
    x0 = torch.zeros(2, 96, 5)
    x1 = torch.ones(2, 96, 5) * 5.0
    g0 = ad.encode(x0)["global_repr"]
    g1 = ad.encode(x1)["global_repr"]
    assert not torch.allclose(g0, g1, atol=1e-4)


def test_vus_pr_and_leak_free_threshold():
    y = np.zeros(200, dtype=np.int64)
    y[80:100] = 1
    rng = np.random.default_rng(0)
    rand_scores = rng.normal(0.0, 0.2, size=200)
    good_scores = rand_scores.copy()
    good_scores[80:100] += 3.0
    vus_good = _compute_vus_pr(y, good_scores)
    vus_rand = _compute_vus_pr(y, rand_scores)
    assert vus_good > 0.80 and vus_good > vus_rand + 0.50
    f1, p, r = _f1_at_threshold(y, good_scores, threshold=1.5)
    assert f1 > 0.90 and p > 0.90 and r > 0.90
