import math

import pandas as pd
import pytest
import torch
from torch.utils.data import TensorDataset

import dynastate_jepa.eval.downstream as downstream
import dynastate_jepa.experiment as experiment
from dynastate_jepa.data.csv_dataset import MultivariateCSVDataset
from dynastate_jepa.data.synthetic import SyntheticLagRegimeDataset
from dynastate_jepa.eval.diagnostics import (dashboard, effective_rank, gate_health, lejepa_proxy,
                                            linear_cka, ood_var_linear_probe, participation_ratio,
                                            synthetic_graph_metrics)
from dynastate_jepa.eval.downstream import evaluate_forecasting, evaluate_ood, evaluate_state
from dynastate_jepa.models.dynastate import DynaStateJEPA


@pytest.fixture
def model():
    torch.set_num_threads(2)
    torch.manual_seed(1)
    return DynaStateJEPA(seq_len=32, patch_len=4, d_model=32, d_slow=12, d_fast=20,
                         d_pred=16, n_heads=4, top_k=3, lag_window=2)


def test_diagnostic_formulas():
    torch.manual_seed(8)
    x = torch.randn(64, 12)
    assert linear_cka(x, x) == pytest.approx(1., abs=1e-6)
    assert linear_cka(x, x @ torch.linalg.qr(torch.randn(12, 12)).Q) == pytest.approx(1., abs=1e-6)
    assert effective_rank(x) > 8 and participation_ratio(x) > 8
    assert effective_rank(x[:, :1].expand_as(x)) == pytest.approx(1., abs=1e-4)
    assert participation_ratio(torch.zeros_like(x)) == 0
    assert lejepa_proxy(.1, 0.) is None
    assert lejepa_proxy(.1, .05) == pytest.approx(.1 / .05**.4)
    y = x[:, :2] @ torch.tensor([[1., 2.], [3., 4.]])
    assert ood_var_linear_probe(x[:48], y[:48], x[48:], y[48:]) > .99
    weights = torch.stack((torch.eye(3), torch.eye(3).roll(1, -1))).unsqueeze(0)
    info = gate_health(weights, torch.tensor([[0, 1]]))
    assert info["self_loop_ratio"] == .5
    assert info["normalized_row_entropy"] == 0
    assert info["regime_switch_edge_variance"] > 0


def test_dashboard_and_state_tracks(model):
    train, test = (SyntheticLagRegimeDataset(length=1000, seq_len=32, stride=32, split=split)
                   for split in ("train", "test"))
    x, meta = next(iter(torch.utils.data.DataLoader(test, batch_size=4)))
    state = evaluate_state(model, train, test, "cpu", batch_size=4, epochs=1)
    assert {"attentive_probe", "mean_pool", "state_ridge", "ood_var"} == state.keys()
    assert len(state["ood_var"]["hidden_channels"]) == 3
    report = dashboard(model, x, .5, meta, state["ood_var"]["r2"])
    assert len(report["linear_cka"]["matrix"]) == 3
    assert report["gate_health"]["self_loop_ratio"] == 0
    assert 0 <= report["transition_r_at_1"] <= 1
    assert math.isfinite(report["delta_t_shuffle_sensitivity"])
    assert math.isfinite(report["lag_mae"]) and 0 <= report["graph_auc"] <= 1
    assert report["ood_var_linear_probe"] == state["ood_var"]["r2"]
    assert all(p.grad is None for p in model.parameters())


def test_synthetic_graph_metrics_keep_fractional_causal_lags():
    graph = torch.eye(2).roll(1, -1)[None, None].expand(1, 2, 2, 2)
    neighbors = graph.argmax(-1, keepdim=True)
    lags = torch.zeros_like(neighbors, dtype=torch.float32)
    lags[:, 1] = -.75
    adj = graph[:, :1].bool().expand(-1, 8, -1, -1)
    raw_lags = torch.zeros_like(adj, dtype=torch.long)
    raw_lags[:, 4:] = 3
    report = synthetic_graph_metrics(dict(G=graph, neighbors=neighbors, tau_hat=lags),
                                     dict(adj=adj, lags=raw_lags), patch_len=4)
    assert report["lag_mae"] == 0
    assert report["lag_grid_oracle_mae"] == .5


def test_sig_weight_warms_up_only_during_first_epoch(model, monkeypatch):
    model.sig_weight = .003
    monkeypatch.setattr(experiment, "build_model", lambda *args, **kwargs: model)
    calls = []
    forward = model.forward_pretrain

    def record(*args, **kwargs):
        if model.training:
            calls.append(kwargs["sig_weight"])
        return forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward_pretrain", record)
    config = dict(dataset="synthetic", length=700, batch_size=4, model=dict(seq_len=32))
    _, report = experiment.train(config, torch.device("cpu"), quick=True, epochs=2)
    assert calls == pytest.approx([.0015, .003, .003, .003])
    assert len(report["history"]) == 2


def test_ood_probe_combines_visible_patch_and_global_states(model, monkeypatch):
    seed = 42
    x = torch.randn(8, 32, 5)
    hidden = torch.randperm(5, generator=torch.Generator().manual_seed(seed))[:1]
    changed = x.clone()
    changed[:, :, hidden] += 100 * torch.randn_like(changed[:, :, hidden])
    visible = torch.ones(8, 5, 8, dtype=torch.bool)
    visible[:, hidden] = False
    with torch.no_grad():
        rep = model.eval().encode(x, visible, graphs=False)
        expected = torch.cat((rep["S_L3"][:, -1], rep["S_global"]), dim=-1)

    def probe(tr_x, tr_y, te_x, te_y):
        torch.testing.assert_close(tr_x, expected[:4])
        torch.testing.assert_close(te_x, expected[4:])
        torch.testing.assert_close(tr_y, x[:4, -1, hidden])
        torch.testing.assert_close(te_y, changed[4:, -1, hidden])
        return .25

    monkeypatch.setattr(downstream, "ood_var_linear_probe", probe)
    train, test = (TensorDataset(windows, torch.zeros(4)) for windows in (x[:4], changed[4:]))
    report = evaluate_ood(model, train, test, "cpu", batch_size=4, seed=seed)
    assert report == {"r2": .25, "hidden_channels": hidden.tolist()}


@pytest.mark.parametrize("pred_len", [24, 96])
def test_csv_downstream_readouts(model, tmp_path, pred_len):
    path = tmp_path / "sensors.csv"
    time = torch.arange(800) / 10
    pd.DataFrame({f"sensor_{i}": (time / (i + 1)).sin().numpy()
                  for i in range(4)}).to_csv(path, index=False)
    train, test = (MultivariateCSVDataset(path, 32, pred_len, split, stride=8) for split in ("train", "test"))
    scores = evaluate_forecasting(model, train, test, "cpu", batch_size=4, epochs=1)
    assert set(scores) == {"last_step_enc_pred_concat", "time_mean_pool", "dlinear"}
    assert all(math.isfinite(value) and value >= 0 for row in scores.values() for value in row.values())
    assert math.isfinite(evaluate_ood(model, train, test, "cpu", batch_size=4)["r2"])
    assert all(p.grad is None for p in model.parameters())
