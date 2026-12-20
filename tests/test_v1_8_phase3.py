"""Coverage for Phase 3 pretraining and encoder-only benchmark readouts."""

import sys
from pathlib import Path

import pytest
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from benchmarking.adapters import DynaStateV18Adapter, build_adapter
from dynastate_jepa.models.dynastate import DynaStateJEPA, LatentIdempotentLoss
from dynastate_jepa.models.layers import CausalMicroTCN, LatentSLS


CONFIG = dict(d_model=24, d_slow=8, d_fast=16, d_pred=16, n_heads=4, n_slots=2, top_k=3)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_v18_pretraining_and_ema(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    model = DynaStateJEPA(seq_len=36, patch_len=6, v18_mode=True, **CONFIG).to(device).train()
    assert model.v16_mode and model.v17_mode and model.v18_mode
    assert not model.use_recon and model.rec_weight == 0 and model.recon_decoder is None
    assert torch.all(model.encoder.raw_patch_gate == 0.5)
    assert model.encoder.micro_gate.count_nonzero() == model.encoder.sls.sls_gate.count_nonzero() == 0
    assert not model.target_encoder.training
    x = torch.randn(4, 36, 7, device=device)
    visible = torch.ones(4, 7, 6, dtype=torch.bool, device=device)
    visible[:, -1] = False
    visible[..., -2:] = False
    masks = dict(visible=visible, target=~visible)
    with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        early, _ = model.forward_pretrain(x, masks, rec_weight=1.0, progress=0.1, return_graph=False)
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        late, _ = model.forward_pretrain(x, masks, rec_weight=1.0, progress=0.8, return_graph=False)
    for losses in (early, late):
        assert all(value.isfinite() for value in losses.values())
        assert losses["recon_loss"].item() == 0
        assert losses["proto_loss"].item() > 0
    assert early["idem_loss"].item() == 0
    assert late["idem_loss"].item() > 0

    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    late["loss"].backward()
    prototypes = model.encoder.prototype_head.prototypes
    teacher = model.target_encoder.prototype_head.prototypes
    before = teacher.detach().clone()
    for param in (model.encoder.micro_gate, model.encoder.sls.sls_gate, prototypes):
        assert param.grad is not None and param.grad.count_nonzero() > 0
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    assert all(p.grad is None for p in model.target_encoder.parameters())
    optimizer.step()
    assert not torch.equal(prototypes, before)
    model.update_ema(momentum=0.75)
    torch.testing.assert_close(teacher, before.lerp(prototypes.detach(), 0.25))


def test_v18_star_is_deterministic_in_training():
    model = DynaStateJEPA(seq_len=24, patch_len=6, v18_mode=True, **CONFIG).train()
    star = model.encoder.star
    h = torch.randn(2, 64, 4, CONFIG["d_model"])
    visible = torch.rand(2, 64, 4) > 0.2
    visible[..., -1] = False
    with torch.no_grad():
        star.star_gate.fill_(0.5)
        reference = star(h, visible)
        for _ in range(3):
            for expected, actual in zip(reference, star(h, visible)):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(star(h, visible, deterministic=True)[1], reference[1], rtol=0, atol=0)
        assert reference[1][:, -1].count_nonzero() == 0


@torch.no_grad()
def test_micro_tcn_causality_at_sample_and_patch_resolution():
    micro = CausalMicroTCN(d_model=24, patch_len=6)
    x = torch.randn(3, 1, 24)
    changed = x.clone()
    changed[..., 13:] += 10
    features = micro.causal_features(x)
    changed_features = micro.causal_features(changed)
    torch.testing.assert_close(changed_features[..., :13], features[..., :13], rtol=0, atol=0)
    assert not torch.equal(changed_features[..., 13:], features[..., 13:])
    tokens = micro(x)
    assert tokens.shape == (3, 4, 24)
    torch.testing.assert_close(micro(changed)[:, :2], tokens[:, :2], rtol=0, atol=0)
    assert not torch.equal(micro(changed)[:, 2:], tokens[:, 2:])


@torch.no_grad()
def test_sls_visibility_and_channel_isolation():
    sls = LatentSLS(24)
    x = torch.randn(2, 3, 4, 24)
    visible = torch.ones(2, 3, 4, dtype=torch.bool)
    visible[..., -1] = False
    torch.testing.assert_close(sls(x, visible), x.masked_fill(~visible[..., None], 0))
    sls.sls_gate.fill_(0.5)
    expected = sls(x, visible)
    changed = x.masked_fill(~visible[..., None], 1e6)
    changed[:, 0] += 5
    actual = sls(changed, visible)
    torch.testing.assert_close(actual[:, 1:], expected[:, 1:], rtol=0, atol=0)
    assert not torch.equal(actual[:, 0], expected[:, 0])
    assert actual[~visible].count_nonzero() == 0


def test_idempotent_loss_uses_matching_visible_support():
    criterion = LatentIdempotentLoss()
    x = torch.randn(2, 3, 5, 8, requires_grad=True)
    visible = torch.rand(2, 3, 5) > 0.3
    target = x.detach().masked_fill(~visible[..., None], 1e6).requires_grad_()
    assert criterion(x, target, visible).item() == 0
    loss = criterion(x, target.roll(1, dims=2), visible)
    assert loss.dtype == torch.float32 and loss.item() > 0
    loss.backward()
    assert target.grad is None
    assert x.grad.isfinite().all() and x.grad[~visible].count_nonzero() == 0


@pytest.mark.parametrize("length,config,patch", [(96, {}, 6), (156, {}, 6), (336, {}, 12),
                                               (100, {}, 4), (200, {}, 4), (96, {"patch_len": 8}, 8)])
def test_v18_adapter_patch_sizes(length, config, patch):
    adapter = build_adapter("dynastate_v1_8", 3, length, {**CONFIG, **config})
    assert isinstance(adapter, DynaStateV18Adapter)
    assert adapter.model.patch_len == patch


@torch.no_grad()
def test_v18_adapter_readouts(monkeypatch):
    adapter = build_adapter("dynastate_v1_8", 3, 96, CONFIG)
    model = adapter.model
    dim = ((2 * CONFIG["n_slots"] + 4) * CONFIG["d_slow"]
           + 9 * CONFIG["d_fast"] + 2 * CONFIG["d_model"] + 4)

    def unexpected(*args, **kwargs):
        pytest.fail("Global encoding should only call the target encoder")

    for c in (3, 12, 64):
        x = torch.randn(2, 96, c)
        perm = torch.randperm(c)
        visible = [0, c - 1]
        remapped = [int((perm == i).nonzero().item()) for i in visible]
        with monkeypatch.context() as patch:
            patch.setattr(model.encoder, "forward", unexpected)
            patch.setattr(model.predictor, "forward", unexpected)
            for indices, permuted_indices in ((None, None), (visible, remapped), ([], []),
                                               ([0], remapped[:1])):
                encoded = adapter.encode(x, indices)
                permuted = adapter.encode(x[..., perm], permuted_indices)
                assert encoded["global_repr"].shape == (2, dim)
                assert encoded["global_repr"].isfinite().all()
                torch.testing.assert_close(permuted["global_repr"], encoded["global_repr"],
                                           rtol=2e-4, atol=2e-5)
            changed = x.clone()
            changed[..., 1:-1] += 1000
            torch.testing.assert_close(adapter.encode(changed, visible)["global_repr"],
                                       adapter.encode(x, visible)["global_repr"], rtol=0, atol=0)
        features, stats = adapter.encode_for_forecast(x)
        torch.testing.assert_close(features, model.encode(x, graphs=False)["h_L2"].flatten(2))
        assert features.shape == (2, c, 16 * CONFIG["d_model"])
        assert features.isfinite().all() and all(stat.isfinite().all() for stat in stats)


@torch.no_grad()
def test_v18_adapter_two_patches_and_one_channel():
    adapter = build_adapter("dynastate_v1_8", 1, 12, CONFIG)
    assert adapter.model.patch_len == 6
    x = torch.randn(2, 12, 1)
    for visible in (None, [0], []):
        encoded = adapter.encode(x, visible)
        assert encoded["global_repr"].isfinite().all()
        assert encoded["channel_repr"].shape == (2, 1, 2 * CONFIG["d_model"])


def test_v17_keeps_legacy_gate_and_state_dict():
    legacy = DynaStateJEPA(seq_len=24, patch_len=6, v17_mode=True, **CONFIG)
    explicit = DynaStateJEPA(seq_len=24, patch_len=6, v17_mode=True, v18_mode=False, **CONFIG)
    explicit.load_state_dict(legacy.state_dict(), strict=True)
    assert torch.all(explicit.encoder.raw_patch_gate == 1)
    assert not explicit.encoder.star.deterministic_train
    assert not hasattr(explicit.encoder, "micro_tcn")
