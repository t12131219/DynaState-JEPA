"""Regression tests for the Phase 1 pure-JEPA model and benchmark readouts."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pytest
import torch

from benchmarking.adapters import DynaStateV16Adapter, build_adapter
from benchmarking.world_model_moat import (
    evaluate_track_c_blackout,
    evaluate_track_d_counterfactual_do,
    evaluate_track_d_relational_anomaly,
)
from dynastate_jepa.losses.sigreg import SIGRegLoss
from dynastate_jepa.models.dynastate import DynaStateJEPA
from dynastate_jepa.models.lag_graph import SparseLagGraphAttention
from dynastate_jepa.models.predictor import DeltaTAdaLNPredictor

MODEL_CONFIG = dict(d_model=32, d_slow=12, d_fast=20, d_pred=16, n_heads=4,
                    n_slots=2, top_k=2, sig_slices=8, patch_len=12)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_v16_pure_jepa_pretrain(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(16)
    adapter = build_adapter("dynastate_v1_6", num_channels=6, context_len=336,
                            config=MODEL_CONFIG).to(torch.device(device))
    assert isinstance(adapter, DynaStateV16Adapter)
    model = adapter.model.train()
    assert not model.use_recon
    assert model.recon_decoder is None
    x = torch.randn(4, 336, 6, device=device)

    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        losses, _ = model.forward_pretrain(x, rec_weight=1.0, progress=0.5, return_graph=False)
    assert all(torch.isfinite(value).all() for value in losses.values())
    assert losses["recon_loss"].item() == 0
    assert losses["pred_loss"].item() > 0
    losses["loss"].backward()
    for parameter in (model.encoder.raw_patch_gate, model.predictor.outputs_depth["tok"].weight,
                      model.predictor.outputs_context.weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    adapter.eval()
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        assert adapter.encode(x)["global_repr"].isfinite().all()
        assert adapter.encode_for_forecast(x)[0].isfinite().all()


def test_half_interval_sigreg_separates_distributions():
    torch.manual_seed(16)
    gaussian = torch.randn(2, 2048, 1)
    # Signs preserve approximately zero mean and unit variance.
    samples = (gaussian, torch.zeros_like(gaussian), gaussian.sign())
    loss = SIGRegLoss(slices=16, half_interval=True, normalize_by_batch=False)
    normalized = SIGRegLoss(slices=16, half_interval=True, normalize_by_batch=True)
    normal, collapsed, non_gaussian = [loss(x) for x in samples]
    assert collapsed > 10 * normal
    assert non_gaussian > 10 * normal
    torch.testing.assert_close(normal, normalized(gaussian) * gaussian.size(-2))


def test_v16_predictor_reaches_patch_zero():
    torch.manual_seed(16)
    # Disable the visible-memory query summary so gradients require an attention edge.
    predictor = DeltaTAdaLNPredictor(d_model=32, d_slow=12, d_fast=20, d_pred=16,
                                    unclamped_horizon=True).eval()
    visible = torch.zeros(1, 2, 28, dtype=torch.bool)
    visible[..., :24] = True
    for space, width, horizon in (("fast", 20, 1), ("slow", 12, 4)):
        tokens = torch.randn(1, 2, 28, width, requires_grad=True)
        prediction = predictor(tokens, visible, torch.tensor([27]), space, horizon)
        gradient, = torch.autograd.grad(prediction.square().sum(), tokens)
        assert gradient[..., 0, :].abs().sum() > 1e-5
        assert torch.count_nonzero(gradient[..., 24:, :]) == 0


def test_v16_dual_band_spectrum_detects_cyclic_roll():
    torch.manual_seed(16)
    # The roll preserves the carrier and shifts the envelope onset.
    t = torch.arange(336, dtype=torch.float32)
    carrier = torch.sin(t.remainder(4) * (torch.pi / 2))
    envelope = torch.zeros_like(t)
    envelope[84:168] = 4
    raw = torch.stack((carrier + envelope, (carrier + envelope).roll(56)), dim=-1)[None]
    graph = SparseLagGraphAttention(32, 336, patch_len=12, fast_spectra=True,
                                    dual_band_spectra=True, use_innovation=False)
    spectra = graph._dual_band_amplitudes(raw, prefix=True)
    assert spectra.shape == (1, 28, 2, 15 + 7)
    macro, micro = spectra.split((15, 7), dim=-1)
    onset = slice(7, 11)
    for band in (macro, micro):
        assert (band[:, onset, 0] - band[:, onset, 1]).norm(dim=-1).min() > 0.5

    # Moving one signed impulse within each patch leaves all seven v1.5
    # magnitudes unchanged, while the signed patch means expose the roll.
    signal = torch.zeros(336)
    signal[::12] = torch.tensor([1., -1., -1., 1., 1., 1., -1.]).repeat(4)
    rolled = torch.stack((signal, signal.roll(56)), dim=-1)[None]
    legacy = SparseLagGraphAttention(32, 336, patch_len=12, fast_spectra=True,
                                     use_innovation=False)
    old = legacy.frequency_features(rolled, patches=28)
    torch.testing.assert_close(old[:, :, 0], old[:, :, 1], atol=1e-6, rtol=0)
    new = graph.frequency_features(rolled, patches=28)
    assert (new[:, :, 0] - new[:, :, 1]).norm(dim=-1).amax() > 0.2

    with_constant = torch.cat((raw, torch.ones_like(raw[..., :1])), dim=-1)
    tokens = torch.randn(1, 3, 28, 32)
    _, edges, _, _ = graph(tokens, with_constant)
    assert edges[..., 2].count_nonzero() == 0
    assert graph(tokens, torch.ones_like(with_constant))[1].isfinite().all()


@torch.no_grad()
def test_v16_permutation_equivariance_and_hidden_channel_isolation():
    torch.manual_seed(16)
    model = DynaStateJEPA(seq_len=336, v16_mode=True, **MODEL_CONFIG).eval()
    x = torch.randn(2, 336, 6)
    visible = torch.ones(2, 6, 28, dtype=torch.bool)
    visible[:, -2:] = False
    visible[:, :, -4:] = False
    permutation = torch.tensor([5, 0, 2, 4, 1, 3])
    positions = torch.arange(24, 28)
    original = model.encode(x, visible=visible, graphs=True)
    permuted = model.encode(x[..., permutation], visible=visible[:, permutation], graphs=True)
    prediction = model.predict(original, positions)
    torch.testing.assert_close(model.predict(permuted, positions), prediction[:, permutation],
                               atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(permuted["G"], original["G"][:, :, permutation][:, :, :, permutation],
                               atol=1e-4, rtol=1e-5)

    perturbed = x.clone()
    perturbed[..., -2:] = torch.randn_like(perturbed[..., -2:]) * 100
    hidden = model.encode(perturbed, visible=visible, graphs=True)
    for name in ("h_L2", "S_L3_slots", "G"):
        torch.testing.assert_close(hidden[name], original[name], atol=0, rtol=0)
    torch.testing.assert_close(model.predict(hidden, positions), prediction, atol=0, rtol=0)
    assert torch.count_nonzero(original["G"][..., -2:]) == 0


@torch.no_grad()
def test_v16_adapter_readouts_and_moat_tracks():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    adapter = build_adapter("dynastate_v1_6", num_channels=12, context_len=336,
                            config=MODEL_CONFIG).to(device).eval()
    x = torch.randn(2, 336, 12, device=device)
    for visible_idx in (None, [0, 2, 5]):
        encoded = adapter.encode(x, visible_idx=visible_idx)
        assert encoded["global_repr"].shape[0] == 2
        assert torch.isfinite(encoded["global_repr"]).all()
        assert encoded["channel_repr"].shape == (2, 12, 28 * 32)
        assert torch.isfinite(encoded["channel_repr"]).all()
    features, stats = adapter.encode_for_forecast(x)
    assert features.shape == (2, 12, 28 * 32)
    assert torch.isfinite(features).all()
    assert all(t.shape == (2, 1, 12) and torch.isfinite(t).all() for t in stats)

    blackout = evaluate_track_c_blackout(adapter, "synthetic", device, context_len=336, quick=True)
    for rate in ("blackout_30pct", "blackout_50pct"):
        assert torch.isfinite(torch.tensor(blackout[rate]["mse"]))
    anomaly = evaluate_track_d_relational_anomaly(adapter, "synthetic", device,
                                                  context_len=336, quick=True)
    for metric in ("total_auroc", "graph_break_auroc"):
        assert 0 <= anomaly[metric] <= 1
    counterfactual = evaluate_track_d_counterfactual_do(adapter, device, context_len=336, quick=True)
    assert counterfactual["descendant_response"] >= 0
    assert torch.isfinite(torch.tensor(counterfactual["causal_discrimination_ratio"]))
