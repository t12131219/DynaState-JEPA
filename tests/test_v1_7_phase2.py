"""Regression coverage for the structured pure-JEPA model and its benchmark."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _path in (_ROOT / "src", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import pytest
import torch
from torch import nn
from torch.utils.data import TensorDataset

from benchmarking import world_model_moat
from benchmarking.adapters import DynaStateV17Adapter, build_adapter
from dynastate_jepa.models.dynastate import DynaStateJEPA
from dynastate_jepa.models.lag_graph import SparseLagGraphAttention
from dynastate_jepa.models.layers import MaskedSTARCore, MultiScaledScalarEncoder
from dynastate_jepa.models.predictor import DeltaTAdaLNPredictor

CONFIG = dict(patch_len=8, d_model=32, d_slow=12, d_fast=20, d_pred=16,
              n_heads=4, n_slots=2, top_k=3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_v17_pure_jepa_and_adapter(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    adapter = build_adapter("dynastate_v1_7", num_channels=7, context_len=32, config=CONFIG).to(device)
    assert isinstance(adapter, DynaStateV17Adapter)
    model = adapter.model.train()
    assert model.v16_mode and model.v17_mode
    assert not model.use_recon and model.rec_weight == 0 and model.recon_decoder is None
    assert torch.all(model.encoder.raw_patch_gate == 1)
    assert model.encoder.diff_gate.count_nonzero() == 0
    assert model.predictor.koopman_gate.count_nonzero() == 0
    x = torch.randn(4, 32, 7, device=device)
    visible = torch.ones(4, 7, 4, dtype=torch.bool, device=device)
    visible[:, -1] = False
    visible[..., -1] = False
    masks = dict(visible=visible, target=~visible)
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        losses, _ = model.forward_pretrain(x, masks, rec_weight=1.0, progress=0.5, return_graph=False)
    assert all(value.isfinite() for value in losses.values())
    assert losses["recon_loss"].item() == 0
    for name in ("moe_loss", "disp_loss", "soft_inst_loss", "context_loss", "sigreg_loss"):
        assert losses[name].item() > 0
    losses["loss"].backward()
    for parameter in (model.encoder.star.star_gate, model.encoder.diff_gate,
                      model.encoder.stage2[0].router.weight, model.encoder.stage2[0].noise_proj.weight,
                      model.predictor.koopman_gate):
        assert parameter.grad is not None and parameter.grad.count_nonzero() > 0
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    assert all(p.grad is None for p in model.target_encoder.parameters())

    adapter.eval()
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        features, stats = adapter.encode_for_forecast(x)
        expected = model.encode(x, graphs=False)["h_L2"].flatten(2)
        torch.testing.assert_close(features, expected)
        assert features.shape == (4, 7, 128) and features.isfinite().all()
        assert all(stat.shape == (4, 1, 7) for stat in stats)
        for indices in (None, [0, 2]):
            result = adapter.encode(x, visible_idx=indices)
            assert result["global_repr"].isfinite().all()
            assert result["channel_repr"].shape == features.shape
        ema = model.target_encoder(x, graphs=False, target_mode=True)
        model.target_encoder.stat_proj.bias.add_(10)
        ema_repeat = model.target_encoder(x, graphs=False, target_mode=True)
        with_stats = model.target_encoder(x, graphs=False, target_mode=False)
        assert not torch.allclose(with_stats["z_slow"], ema["z_slow"])
        torch.testing.assert_close(ema_repeat["z_slow"], ema["z_slow"], rtol=0, atol=0)
        original_summary = adapter.encode(x)["global_repr"]
        model.encoder.stat_proj.bias.add_(10)
        torch.testing.assert_close(adapter.encode(x)["global_repr"], original_summary, rtol=0, atol=0)


def test_multiscale_scalar_extremes():
    encoder = MultiScaledScalarEncoder(d_stat=16)
    magnitudes = torch.logspace(-4, 4, 9)
    values = torch.cat((-magnitudes, torch.zeros(1), magnitudes)).unsqueeze(-1).requires_grad_()
    output = encoder(values)
    assert output.shape == (19, 16) and output.isfinite().all()
    assert not torch.allclose(output[0], output[-1])
    output.square().mean().backward()
    assert values.grad.isfinite().all()


def test_star_visibility_and_permutation():
    torch.manual_seed(17)
    star = MaskedSTARCore(16, 8).train()
    h = torch.randn(2, 7, 4, 16)
    visible = torch.rand(2, 7, 4) > 0.3
    visible[..., -1] = False
    torch.testing.assert_close(star(h, visible, deterministic=True)[0], h, rtol=0, atol=0)
    with torch.no_grad():
        star.star_gate.fill_(0.3)
    expected = star(h, visible, deterministic=True)
    changed = h.masked_fill(~visible[..., None], 1e6)
    result = star(changed, visible, deterministic=True)
    torch.testing.assert_close(result[0][visible], expected[0][visible], rtol=0, atol=0)
    for actual, ref in zip(result[1:], expected[1:]):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    permutation = torch.randperm(7)
    actual = star(h[:, permutation], visible[:, permutation], deterministic=True)
    torch.testing.assert_close(actual[0], expected[0][:, permutation])
    torch.testing.assert_close(actual[1], expected[1])
    torch.testing.assert_close(actual[2], expected[2])
    assert expected[1][:, -1].count_nonzero() == expected[2][:, -1].count_nonzero() == 0
    torch.testing.assert_close(star.eval()(h, visible)[1], expected[1])
    random_outputs = [star.train()(h, visible)[1] for _ in range(3)]
    assert any(not torch.equal(other, random_outputs[0]) for other in random_outputs[1:])
    assert all(x.isfinite().all() and x[:, -1].count_nonzero() == 0 for x in random_outputs)


@torch.no_grad()
def test_tri_region_moe_channel_agnostic_and_masked():
    torch.manual_seed(17)
    layer = SparseLagGraphAttention(32, 32, top_k=3, patch_len=8, tri_region_moe=True).eval()
    for c in (7, 21):
        raw, tokens = torch.randn(2, 32, c), torch.randn(2, c, 4, 32)
        raw[..., 0] = 1
        visible = torch.ones(2, c, 4, dtype=torch.bool)
        visible[:, -1] = False
        output, graph, lags, _ = layer(tokens, raw, visible)
        assert graph[..., [0, c - 1]].count_nonzero() == 0
        assert (lags <= 0).all()
        permutation = torch.randperm(c)
        permuted = layer(tokens[:, permutation], raw[..., permutation], visible[:, permutation])
        torch.testing.assert_close(permuted[0], output[:, permutation], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(permuted[1], graph[:, :, permutation][:, :, :, permutation])
        unobserved = torch.zeros_like(visible)
        torch.testing.assert_close(layer(tokens, raw, unobserved)[0], tokens, rtol=0, atol=0)
    assert layer.last_moe_loss.isfinite()


@torch.no_grad()
def test_v17_prediction_uses_visible_star_fallback():
    torch.manual_seed(17)
    model = DynaStateJEPA(seq_len=32, v17_mode=True, **CONFIG).eval()
    x = torch.randn(2, 32, 7)
    visible = torch.ones(2, 7, 4, dtype=torch.bool)
    visible[:, -2:] = False
    visible[..., -1] = False
    positions = torch.tensor([3])
    rep = model.encode(x, visible)
    pred = model.predict(rep, positions)
    without_core = dict(rep, star_core=torch.zeros_like(rep["star_core"]))
    assert not torch.allclose(model.predict(without_core, positions)[:, -2:], pred[:, -2:])
    changed = x.masked_fill(~visible.transpose(1, 2).repeat_interleave(8, dim=1), 1000)
    torch.testing.assert_close(model.predict(model.encode(changed, visible), positions), pred, rtol=0, atol=0)
    perm = torch.randperm(7)
    torch.testing.assert_close(model.predict(model.encode(x[..., perm], visible[:, perm]), positions),
                               pred[:, perm])


def test_koopman_identity_and_damped_rotation():
    predictor = DeltaTAdaLNPredictor(d_model=8, d_slow=3, d_fast=5, d_pred=8, n_heads=2,
                                    koopman_prior=True).eval()
    slow = torch.randn(2, 3)
    fast = torch.tensor([[1., 0., 0., 1., 2.], [1., 0., 0., 1., 2.]])
    unchanged, original = predictor.koopman(slow, fast, torch.zeros(2))
    torch.testing.assert_close(unchanged, slow, rtol=0, atol=0)
    torch.testing.assert_close(original, fast, rtol=0, atol=0)
    _, rotated = predictor.koopman(slow, fast, torch.tensor([0.5, 0.5001]))
    assert (rotated[:, 1] > 0).all() and (rotated[:, 2] < 0).all()
    assert (rotated[:, :2].norm(dim=-1) < 1).all()
    torch.testing.assert_close(rotated[0], rotated[1], atol=1e-4, rtol=0)
    torch.testing.assert_close(rotated[:, -1], fast[:, -1])


@torch.no_grad()
def test_track_d1_total_follows_graph_when_regime_is_anticorrelated(monkeypatch):
    t = torch.arange(32, dtype=torch.float32)
    x = (1 + torch.arange(32, dtype=torch.float32)[:, None, None] / 32) * t[None, :, None]
    x = x.expand(-1, -1, 4).clone()
    monkeypatch.setattr(world_model_moat, "build_dataset", lambda *a, **kw: TensorDataset(x, x))

    class GraphModel(nn.Module):
        def encode(self, data, graphs=True):
            spread = (data - data.mean(-1, keepdim=True)).square().mean((1, 2))
            return {"G": spread[:, None, None, None].expand(-1, 1, 4, 4)}

        def predict(self):
            raise AssertionError("Track D-1 uses encoded graphs")

    class Adapter(nn.Module):
        forecast_mode = "per_channel"
        model = GraphModel()

        def encode(self, data):
            aligned = (data == data[..., :1]).all((1, 2))
            regime = torch.where(aligned, data[:, -1, 0], 40.0)
            return {"global_repr": regime[:, None]}

        def encode_for_forecast(self, data):
            return data.new_zeros(data.size(0), data.size(2), 32), None

    metrics = world_model_moat.evaluate_track_d_relational_anomaly(
        Adapter(), "synthetic", torch.device("cpu"), context_len=32, quick=True)
    assert metrics["regime_distance_auroc"] < 0.5
    # Protocol v8: graph_break is reported as a separate interpretability column (not mixed into unified total).
    assert metrics["graph_break_auroc"] == 1.0
    assert 0.0 <= metrics["total_auroc"] <= 1.0


@torch.no_grad()
def test_v17_adapter_track_d1_smoke():
    adapter = build_adapter("dynastate_v1_7", num_channels=12, context_len=32, config=CONFIG)
    metrics = world_model_moat.evaluate_track_d_relational_anomaly(
        adapter, "synthetic", torch.device("cpu"), context_len=32, quick=True)
    for name in ("total_auroc", "graph_break_auroc", "surprise_auroc"):
        assert 0 <= metrics[name] <= 1
