import pytest
import torch

from dynastate_jepa.losses.objectives import MaskGenerator, compute_mvp_loss
from dynastate_jepa.losses.sigreg import SIGRegLoss
from dynastate_jepa.models.baselines import build_model
from dynastate_jepa.models.dynastate import DynaStateJEPA, GradScale
from dynastate_jepa.models.lag_graph import SparseLagGraphAttention
from dynastate_jepa.models.layers import (AdaLNZero, MovingAvgDecomp, MultiScaleDilatedTCN,
                                         RevIN, RotaryEmbedding1D, sparsemax)

SMALL = dict(seq_len=32, patch_len=4, d_model=32, d_slow=12, d_fast=20,
             d_pred=16, n_heads=4, top_k=3, lag_window=2, sig_slices=8)


@pytest.fixture(autouse=True)
def runtime():
    torch.set_num_threads(2)
    torch.manual_seed(11)


def test_normalization_tokenizer_and_rope():
    x = torch.randn(3, 32, 4, requires_grad=True)
    norm, stats = RevIN()(x)
    assert torch.allclose(RevIN.inverse(norm, stats), x, atol=1e-6)
    visible = torch.ones_like(x, dtype=torch.bool)
    visible[:, :, 0] = False
    assert RevIN()(x, visible)[0][:, :, 0].count_nonzero() == 0
    trend, seasonal = MovingAvgDecomp()(norm.transpose(1, 2).reshape(-1, 32))
    assert torch.allclose(trend + seasonal, norm.transpose(1, 2).reshape(-1, 32), atol=1e-6)
    tokens = MultiScaleDilatedTCN(32, 4)(trend, seasonal)
    assert tokens.shape == (12, 8, 32)
    rotated = RotaryEmbedding1D()(tokens)
    assert torch.allclose(rotated.norm(dim=-1), tokens.norm(dim=-1), atol=1e-6)
    normalized, gate = AdaLNZero(32)(tokens, tokens)
    assert torch.allclose(normalized, torch.nn.functional.layer_norm(tokens, (32,)))
    assert gate.count_nonzero() == 0
    rotated.square().mean().backward()
    assert x.grad.abs().sum() > 0


def test_sparsemax_and_graph_gradients():
    logits = torch.tensor([[2., 1.5, -1.]], requires_grad=True)
    result = sparsemax(logits)
    torch.testing.assert_close(result, torch.tensor([[.75, .25, 0.]]))
    result[0, 0].backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[.5, -.5, 0.]]))
    graph = SparseLagGraphAttention(32, 32, 3, 2)
    raw = torch.randn(2, 32, 5)
    legacy = SparseLagGraphAttention(32, 32, 3, 2, use_innovation=False)
    torch.testing.assert_close(legacy.frequency_features(raw),
                               legacy.frequency_features(raw.roll(5, dims=1)), atol=1e-6, rtol=1e-5)
    tokens = torch.randn(2, 5, 8, 32, requires_grad=True)
    mixed, weights, lag, neighbors = graph(tokens, raw, tau_s=.3)
    assert mixed.shape == tokens.shape
    assert weights.shape == (2, 8, 5, 5)
    assert lag.shape == neighbors.shape == (2, 8, 5, 3)
    assert (lag >= -2).all() and (lag <= 0).all()
    assert weights.diagonal(dim1=-1, dim2=-2).count_nonzero() == 0
    assert (weights.count_nonzero(-1) <= 3).all()
    torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    mixed.square().mean().backward()
    for tensor in (tokens, graph.metric.weight, graph.lag_bias, graph.dist_scale):
        assert torch.isfinite(tensor.grad).all() and tensor.grad.abs().sum() > 0


def test_causal_lag_graph_has_no_future_patch_leakage():
    graph = SparseLagGraphAttention(32, 32, top_k=2, lag_window=2, causal_lag=True)
    tokens = torch.randn(2, 5, 8, 32, requires_grad=True)
    raw = torch.randn(2, 32, 5, requires_grad=True)
    visible = torch.ones(2, 5, 8, dtype=torch.bool)
    visible[:, 2, :4] = False
    mixed, edges, lags, neighbors = graph(tokens, raw, visible)
    for end in (1, 4, 7):
        with torch.no_grad():
            changed_tokens, changed_raw, changed_visible = tokens.clone(), raw.clone(), visible.clone()
            changed_tokens[:, :, end:] = 100 * torch.randn_like(tokens[:, :, end:])
            changed_raw[:, end * 4:] = 100 * torch.randn_like(raw[:, end * 4:])
            changed_visible[:, :, end:] = ~visible[:, :, end:]
            other = graph(changed_tokens, changed_raw, changed_visible)
        torch.testing.assert_close(mixed[:, :, :end], other[0][:, :, :end], rtol=0, atol=0)
        for expected, modified in zip((edges, lags, neighbors), other[1:]):
            torch.testing.assert_close(expected[:, :end], modified[:, :end], rtol=0, atol=0)
    mixed[:, :, :4].square().sum().backward()
    assert tokens.grad[:, :, 4:].count_nonzero() == raw.grad[:, 16:].count_nonzero() == 0


def test_lag_expectation_is_fractional_and_shift_is_sharp():
    graph = SparseLagGraphAttention(8, 16, top_k=1, lag_window=2, use_innovation=False)
    with torch.no_grad():
        graph.qkv.weight[:16].zero_()
        graph.qkv.bias[:16].zero_()
        graph.lag_bias.zero_()
    tokens, raw = torch.randn(1, 2, 4, 8), torch.randn(1, 16, 2)
    mixed, _, lags, _ = graph(tokens, raw)
    expected_lags = torch.tensor([0., -.5, -1., -1.])[None, :, None, None].expand_as(lags)
    torch.testing.assert_close(lags, expected_lags)
    values = graph.qkv(graph.norm(tokens)).chunk(3, -1)[-1]
    torch.testing.assert_close(mixed, tokens + graph.output(values.flip(1)[:, :, [0, 0, 0, 1]]))

    graph.causal_lag = False
    _, _, lags, neighbors = graph(tokens, raw)
    expected_lags = torch.tensor([1., .5, -.5, -1.])[None, :, None, None].expand_as(lags)
    torch.testing.assert_close(lags, expected_lags)
    assert neighbors.shape == (1, 2, 1)


def test_lag_graph_with_single_channel_or_no_visible_source():
    graph = SparseLagGraphAttention(32, 32)
    tokens = torch.randn(1, 1, 8, 32)
    mixed, weights, lag, _ = graph(tokens, torch.randn(1, 32, 1))
    torch.testing.assert_close(mixed, tokens)
    assert weights.count_nonzero() == 0 and lag.numel() == 0
    tokens = torch.randn(1, 4, 8, 32)
    mixed, weights, _, _ = graph(tokens, torch.randn(1, 32, 4),
                                torch.zeros(1, 4, 8, dtype=torch.bool))
    torch.testing.assert_close(mixed, tokens)
    assert weights.count_nonzero() == 0


def test_v1_lag_graph_checkpoint_loads_with_unit_distance_scale():
    graph = SparseLagGraphAttention(8, 16, causal_lag=False)
    legacy = {key: value for key, value in graph.state_dict().items() if key != "dist_scale"}
    graph.load_state_dict(legacy)
    torch.testing.assert_close(torch.nn.functional.softplus(graph.dist_scale), torch.tensor(1.))


def test_v1_1_lag_graph_checkpoint_loads_into_v1_2():
    legacy = SparseLagGraphAttention(8, 16, use_innovation=False)
    graph = SparseLagGraphAttention(8, 16)
    graph.load_state_dict(legacy.state_dict(), strict=True)
    raw = torch.randn(2, 16, 5)
    torch.testing.assert_close(graph.frequency_features(raw, 4), legacy.frequency_features(raw, 4))
    torch.testing.assert_close(graph.dist_scale, legacy.dist_scale)


def test_sigreg_gaussian_collapse_and_gradscale():
    reg = SIGRegLoss(slices=64, normalize_by_batch=False)
    normal = torch.randn(2048, 16, requires_grad=True)
    collapsed = torch.zeros_like(normal)
    rank_one = normal[:, :1].expand_as(normal)
    normal_loss = reg(normal)
    assert normal_loss < 3.
    assert reg(collapsed) > 100.
    assert reg(rank_one) > 5 * normal_loss
    normal_loss.backward()
    assert normal.grad.abs().sum() > 0
    expected = len(collapsed) * torch.trapezoid(
        (1 - (-reg.grid.square() / 2).exp()).square() * (-reg.grid.square() / 2).exp(),
        reg.grid)
    torch.testing.assert_close(reg(collapsed), expected)
    x = torch.tensor([2.], requires_grad=True)
    torch.testing.assert_close(GradScale(.25)(x), x)
    GradScale(.25)(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([.25]))
    result = compute_mvp_loss(torch.tensor([0.]), torch.tensor([2.]), torch.tensor(3.),
                              torch.tensor([0.]), torch.tensor([4.]), .1, .5)
    assert result["loss"].item() == pytest.approx(4.3)


def test_normalized_sigreg_loss_and_gradient_are_repeat_invariant():
    reg = SIGRegLoss(slices=64)
    torch.testing.assert_close(reg(torch.zeros(32, 16)), reg(torch.zeros(128, 16)))
    rank_one = (torch.randn(32, 1).expand(-1, 16) + .2).requires_grad_()
    repeated = rank_one.detach().repeat(4, 1).requires_grad_()
    torch.manual_seed(12)
    small = reg(rank_one)
    torch.manual_seed(12)
    large = reg(repeated)
    small.backward()
    large.backward()
    torch.testing.assert_close(small, large)
    torch.testing.assert_close(rank_one.grad, repeated.grad.reshape(4, 32, 16).sum(0))
    assert reg(torch.randn(2048, 16)) < .2 * reg(torch.randn(2048, 1).expand(-1, 16))


def test_innovation_correlation_prefers_planted_edge_and_lag():
    graph = SparseLagGraphAttention(8, 32, top_k=2, lag_window=2)
    with torch.no_grad():
        graph.qkv.weight[:16].zero_()
        graph.qkv.bias[:16].zero_()
        graph.lag_bias.zero_()
        graph.edge_q.weight.zero_()
        graph.edge_q.bias.zero_()
        graph.dist_scale.fill_(-30.)
        graph.corr_scale.fill_(2.)
    innovations = torch.randn(1, 32, 3)
    innovations[:, 0] = 0.
    innovations[:, 16:24, 0] = innovations[:, 8:16, 1]
    innovations[:, :, 2] = 0.
    raw = innovations.cumsum(dim=1)
    tokens = torch.randn(1, 3, 4, 8)
    _, edges, lags, neighbors = graph(tokens, raw, tau_s=.05)
    assert edges[0, 2, 0, 1] > .95
    torch.testing.assert_close(lags[0, 2, 0, neighbors[0, 2, 0] == 1],
                               torch.tensor([-1.]), atol=.01, rtol=0.)


def test_sparse_innovation_graph_forward_backward_at_321_channels():
    graph = SparseLagGraphAttention(128, 128, top_k=8, lag_window=3)
    tokens = torch.randn(1, 321, 16, 128, requires_grad=True)
    raw = torch.randn(1, 128, 321)
    mixed, edges, lags, neighbors = graph(tokens, raw, return_dense=False)
    assert edges is None
    assert lags.shape == neighbors.shape == (1, 16, 321, 8)
    assert torch.isfinite(mixed).all() and torch.isfinite(lags).all()
    mixed.square().mean().backward()
    for parameter in (tokens, graph.diff_metric.weight, graph.corr_scale):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0


def test_encoder_masking_ema_and_subspace_binding():
    model = DynaStateJEPA(**SMALL)
    x = torch.randn(4, 32, 6)
    masks = MaskGenerator()(4, 8, 6)
    expanded = masks["visible"].transpose(1, 2).repeat_interleave(4, dim=1)
    altered = torch.where(expanded, x, 500 * torch.randn_like(x))
    model.eval()
    rep = model.encode(x, masks["visible"])
    other = model.encode(altered, masks["visible"])
    for name, shape in (("h_L1", (4, 6, 8, 32)), ("h_L2", (4, 6, 8, 32)),
                        ("z_slow", (4, 6, 8, 12)), ("z_fast", (4, 6, 8, 20)),
                        ("S_L3", (4, 8, 12)), ("S_global", (4, 12))):
        assert rep[name].shape == shape
        torch.testing.assert_close(rep[name], other[name])
    pred = model.predict(rep, torch.arange(8))
    changed = model.predict(dict(rep, z_fast=rep["z_fast"] + torch.randn_like(rep["z_fast"])),
                            torch.arange(8))
    torch.testing.assert_close(pred[..., :12], changed[..., :12])
    assert not torch.allclose(pred[..., 12:], changed[..., 12:])
    calls = []
    hook = model.target_encoder.register_forward_pre_hook(lambda _, args: calls.append(args))
    model.train()
    losses, diag = model.forward_pretrain(x, masks)
    hook.remove()
    assert len(calls) == 1 and len(calls[0]) == 1 and calls[0][0] is x
    assert not model.target_encoder.training and not diag["target"].requires_grad
    assert (diag["tau_hat"] <= 0).all()
    losses["loss"].backward()
    assert all(p.grad is None for p in model.target_encoder.parameters())
    assert model.encoder.tokenizer.patch.weight.grad.abs().sum() > 0
    assert model.encoder.rotation.grad.abs().sum() > 0
    assert model.recon[-1].weight.grad.abs().sum() > 0
    assert model.projector.net[0].weight.grad.abs().sum() > 0
    target = next(model.target_encoder.parameters())
    online = next(model.encoder.parameters())
    before = target.detach().clone()
    with torch.no_grad():
        online.add_(1)
    model.update_ema(.9)
    torch.testing.assert_close(target, before.lerp(online, .1))


def test_sig_weight_override():
    model = DynaStateJEPA(**SMALL, sig_weight=.05, use_recon=False)
    x = torch.randn(4, 32, 5)
    for override in (None, 0., .003):
        losses, _ = model.forward_pretrain(x, sig_weight=override)
        weight = model.sig_weight if override is None else override
        torch.testing.assert_close(losses["loss"], losses["pred_loss"] + weight * losses["sigreg_loss"])
        assert losses["sigreg_loss"] > 0
    assert model.sig_weight == .05


@pytest.mark.parametrize("variant", ["mode1_naive", "mode2_naive", "vanilla_jepa", "ci_patch_jepa"])
def test_baseline_variants(variant):
    model = build_model(variant, **SMALL)
    loss, _ = model.forward_pretrain(torch.randn(3, 32, 5))
    assert torch.isfinite(loss["loss"])
    assert loss["sigreg_loss"] == loss["recon_loss"] == 0
    loss["loss"].backward()
    assert model.encoder.tokenizer.patch.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"))])
def test_two_training_steps(device):
    dimensions = {} if device == "cuda" else SMALL
    model = DynaStateJEPA(**dimensions, sigreg_scope="all").to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler(device, init_scale=1024., enabled=device == "cuda")
    shape = (64, 128, 21) if device == "cuda" else (4, 32, 5)
    for i in range(2):
        optimizer.zero_grad()
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            losses, _ = model.forward_pretrain(torch.randn(*shape, device=device),
                                               tau_s=1. - i * .9, return_graph=False)
        assert all(torch.isfinite(value) for value in losses.values())
        scaler.scale(losses["loss"]).backward()
        scaler.unscale_(optimizer)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        scaler.step(optimizer)
        scaler.update()
        model.update_ema()
