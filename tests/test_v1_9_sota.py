"""Coverage for v1.9 training, encoder readouts, and latent anomaly scoring."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarking import run_anomaly_benchmark as anomaly
from benchmarking.adapters import DynaStateV19Adapter, build_adapter
from dynastate_jepa.models.dynastate import DynaStateJEPA


CONFIG = dict(d_model=24, d_slow=8, d_fast=16, d_pred=16, n_heads=4, n_slots=2, top_k=3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_v19_pretraining_weights_and_ema(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    torch.manual_seed(19)
    model = DynaStateJEPA(seq_len=24, patch_len=4, v19_mode=True, use_recon=True, **CONFIG).to(device).train()
    assert model.v19_mode and model.v18_mode and model.v17_mode and model.v16_mode
    assert model.encoder.v19_mode and model.target_encoder.v19_mode
    assert not model.use_recon and model.rec_weight == 0 and model.recon_decoder is None
    assert not model.target_encoder.training
    x = torch.randn(3, 24, 12, device=device)
    visible = torch.ones(3, 12, 6, dtype=torch.bool, device=device)
    visible[:, -1] = False
    visible[..., -2:] = False
    masks = dict(visible=visible, target=~visible)

    for progress, idem_weight in [(0.30, 0.0), (0.425, 0.01), (0.8, 0.02)]:
        with torch.set_grad_enabled(progress == 0.8), torch.autocast(
            device, dtype=torch.float16, enabled=device == "cuda"
        ):
            losses, _ = model.forward_pretrain(x, masks, rec_weight=1, progress=progress, return_graph=False)
        assert all(value.isfinite() for value in losses.values())
        assert losses["recon_loss"].item() == 0
        assert (losses["idem_loss"].item() > 0) == (idem_weight > 0)
        expected = (losses["pred_loss"] + losses["context_loss"] + losses["slot_alignment_loss"]
                    + model.sig_weight * losses["sigreg_loss"] + model.slot_ortho_weight * losses["slot_ortho_loss"]
                    + 0.01 * losses["moe_loss"] + 0.10 * losses["disp_loss"] + 0.02 * losses["soft_inst_loss"]
                    + 0.02 * losses["proto_loss"] + idem_weight * losses["idem_loss"])
        torch.testing.assert_close(losses["loss"], expected)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    losses["loss"].backward()
    online = model.encoder.prototype_head.prototypes
    teacher = model.target_encoder.prototype_head.prototypes
    before = teacher.detach().clone()
    assert online.grad is not None and online.grad.count_nonzero() > 0
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    assert all(p.grad is None for p in model.target_encoder.parameters())
    optimizer.step()
    assert not torch.equal(online, before)
    model.update_ema(momentum=0.75)
    torch.testing.assert_close(teacher, before.lerp(online.detach(), 0.25))


@pytest.mark.parametrize("length, override, patch_len", [
    (96, {}, 4), (144, {}, 4), (156, {}, 4), (336, {}, 12), (150, {}, 6),
    (168, {}, 12), (164, {}, 4), (96, {"patch_len": 8}, 8),
])
def test_v19_patch_selection(length, override, patch_len):
    adapter = build_adapter("dynastate_v1_9", 3, length, {**CONFIG, **override})
    assert isinstance(adapter, DynaStateV19Adapter)
    assert adapter.model.v19_mode and adapter.model.patch_len == patch_len


@pytest.mark.parametrize("channels", [1, 3, 12, 80])
def test_v19_global_readout(channels, monkeypatch):
    adapter = DynaStateV19Adapter(channels, 24, CONFIG)
    model = adapter.model
    x = torch.randn(2, 24, channels)
    permutation = torch.randperm(channels)
    dim = ((2 * CONFIG["n_slots"] + 4) * CONFIG["d_slow"] + 14 * CONFIG["d_fast"]
           + 2 * CONFIG["d_model"] + 4 + 16)

    def unexpected(*args, **kwargs):
        pytest.fail("Global readout should only use the EMA encoder")

    with torch.no_grad():
        # Exercise the trained branches of the EMA encoder.
        model.target_encoder.micro_gate.fill_(0.5)
        model.target_encoder.sls.sls_gate.fill_(0.5)
        model.target_encoder.star.star_gate.fill_(0.5)
    monkeypatch.setattr(model.encoder, "forward", unexpected)
    monkeypatch.setattr(model.predictor, "forward", unexpected)
    for visible in (None, [0], [], list(range(0, channels, 2))):
        remapped = None if visible is None else [i for i, ch in enumerate(permutation.tolist()) if ch in visible]
        result = adapter.encode(x, visible)
        permuted = adapter.encode(x[..., permutation], remapped)
        assert result["global_repr"].shape == (2, dim)
        assert result["global_repr"].isfinite().all()
        torch.testing.assert_close(result["global_repr"], permuted["global_repr"], rtol=2e-4, atol=2e-5)
        assert result["channel_repr"].shape == (2, channels, 6 * CONFIG["d_model"])
        assert "raw_norm" not in result


def test_v19_two_patch_fallback_and_coupling_ties():
    adapter = DynaStateV19Adapter(1, 8, CONFIG)
    x = torch.randn(2, 8, 1)
    assert adapter.encode(x)["global_repr"].isfinite().all()
    assert adapter.encode(x, [])["global_repr"][:, -(16 + 5 * CONFIG["d_fast"]):-16].count_nonzero() == 0
    vectors = torch.zeros(1, 80, 16)
    indices = torch.rand(1, 80, 16).argsort(dim=-1)[..., :8]
    vectors.scatter_(-1, indices, 1)
    fast = vectors.reshape(1, 80, 2, 8)
    assert vectors.var(dim=-1).unique().numel() == 1
    coupling = adapter._channel_coupling(fast)
    torch.testing.assert_close(coupling, adapter._channel_coupling(fast[:, torch.randperm(80)]))


@pytest.mark.parametrize("length,channels", [(8, 1), (20, 3), (24, 12), (24, 80)])
@torch.no_grad()
def test_v19_latent_prediction_error(length, channels, monkeypatch):
    adapter = DynaStateV19Adapter(channels, length, CONFIG)
    model = adapter.model.eval()
    x = torch.randn(2, length, channels)
    permutation = torch.randperm(channels)
    target = model.target_latents(model.target_encoder(x, graphs=False, target_mode=True))
    positions = torch.arange(length // model.patch_len)
    masks_seen = []
    encode = model.encode

    def record_encode(batch, *, visible, graphs):
        assert not graphs
        masks_seen.append(visible.clone())
        return encode(batch, visible=visible, graphs=graphs)

    monkeypatch.setattr(model, "encode", record_encode)
    score = adapter.latent_anomaly_score(x)
    assert score.shape == x.shape and score.dtype == torch.float32
    assert score.isfinite().all() and not score.requires_grad
    assert len(masks_seen) == 2
    torch.testing.assert_close(masks_seen[0], (positions % 2 == 0).expand_as(masks_seen[0]))
    torch.testing.assert_close(masks_seen[1], ~masks_seen[0])
    for visible in masks_seen:
        rep = encode(x, visible=visible, graphs=False)
        expected = (model.predict(rep, positions) - target).square().mean(dim=-1)
        actual = score[:, ::model.patch_len].transpose(1, 2)
        torch.testing.assert_close(actual[~visible], expected[~visible])
    torch.testing.assert_close(score.reshape(2, -1, model.patch_len, channels),
                               score[:, ::model.patch_len, None].expand(-1, -1, model.patch_len, -1))
    torch.testing.assert_close(adapter.latent_anomaly_score(x[..., permutation]), score[..., permutation],
                               rtol=2e-4, atol=2e-5)


def test_v19_anomaly_components_and_config():
    x = torch.randn(2, 24, 3)
    for version in ("dynastate_v1_8", "dynastate_v1_9"):
        adapter = build_adapter(version, 3, 24, CONFIG)
        head = nn.Linear((24 // adapter.model.patch_len) * CONFIG["d_model"], 24)
        components = anomaly._compute_window_ad_components(adapter.eval(), head, x)
        assert ("lat_err_ch" in components) == adapter.model.v19_mode
        if adapter.model.v19_mode:
            np.testing.assert_allclose(components["lat_err_ch"], adapter.latent_anomaly_score(x).numpy())

    for filename in ("sota_benchmark_v4_v19.yaml", "classification_uea10.yaml", "anomaly_mtsad5.yaml"):
        config = yaml.safe_load((ROOT / "benchmarking" / "configs" / filename).read_text())
        assert "dynastate_v1_9" in config["ssl_models"]
        assert "patch_len" not in config["model_configs"]["dynastate_v1_9"]
        if filename == "sota_benchmark_v4_v19.yaml":
            assert "dynastate_v1_9" in config["ssl_models"] and "shufflemtm" in config["ssl_models"] and config["include_dlinear"]


@pytest.mark.parametrize("use_latent", [False, True])
def test_anomaly_fusion_uses_normal_only_calibration(use_latent, monkeypatch):
    train = np.arange(1, 17, dtype=np.float32).reshape(8, 2)
    test = np.arange(6, 14, dtype=np.float32).reshape(4, 2)
    labels = np.array([0, 0, 1, 1])
    scored = []
    roc_auc = anomaly.roc_auc_score

    def components(adapter, head, xb):
        x = xb.numpy()
        result = {"sq_err_ch": x ** 2, "global_repr": np.zeros((len(x), 1))}
        if use_latent:
            result["lat_err_ch"] = x ** 3
        return result

    def record_scores(y, scores):
        scored.append(scores.copy())
        return roc_auc(y, scores)

    monkeypatch.setattr(anomaly, "_compute_window_ad_components", components)
    monkeypatch.setattr(anomaly, "roc_auc_score", record_scores)
    adapter = DynaStateV19Adapter(2, 8, CONFIG)
    anomaly._evaluate_mtsad_pointwise(adapter, nn.Identity(), train, test, labels,
                                      torch.device("cpu"), win_size=4, batch_size=1)

    def calibrated(power):
        ref = (train ** power)[None]
        mu = ref.mean(axis=(0, 1), keepdims=True)
        sd = ref.std(axis=(0, 1), keepdims=True)
        ref_agg = anomaly._aggregate_channel_z_err(ref, mu, sd)
        test_agg = anomaly._aggregate_channel_z_err((test ** power)[None], mu, sd)
        return ((test_agg - ref_agg.mean()) / ref_agg.std())[0]

    expected = 0.70 * calibrated(2) + 0.15 * calibrated(3) if use_latent else 0.85 * calibrated(2)
    np.testing.assert_allclose(scored[0], expected, atol=1e-6)
    np.testing.assert_allclose(scored[1], calibrated(2), atol=1e-6)
