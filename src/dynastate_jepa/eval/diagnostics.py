"""Frozen encoder diagnostics with chronological train/test probes."""

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score


def _spectrum(x):
    x = x.detach().reshape(-1, x.size(-1)).float()
    x = x - x.mean(0)
    values = torch.linalg.eigvalsh(x.T @ x).clamp_min(0)
    return values / values.sum().clamp_min(1e-30)


def effective_rank(x):
    p = _spectrum(x)
    return float(torch.exp(-torch.special.xlogy(p, p).sum())) if p.any() else 0.


def participation_ratio(x):
    p = _spectrum(x)
    return float(1 / p.square().sum()) if p.any() else 0.


def linear_cka(x, y):
    x = x.detach().reshape(len(x), -1).float()
    y = y.detach().reshape(len(y), -1).float()
    x, y = x - x.mean(0), y - y.mean(0)
    cross = (x.T @ y).square().sum()
    norm = torch.linalg.matrix_norm(x.T @ x) * torch.linalg.matrix_norm(y.T @ y)
    return float((cross / norm.clamp_min(1e-30)).clamp(0, 1))


def gate_health(graph, regime=None):
    if graph is None:
        return None
    graph = graph.detach().float()
    diagonal = graph.diagonal(dim1=-2, dim2=-1)
    entropy = -torch.special.xlogy(graph, graph).sum(-1)
    active = graph.sum(-1) > 0
    total = graph.sum().clamp_min(1e-30)
    centers = [] if regime is None else [graph[regime == r].mean(0) for r in regime.unique()]
    variability = float(torch.stack(centers).var(0, unbiased=False).mean()) if len(centers) > 1 else None
    return dict(self_loop_ratio=float(diagonal.sum() / total),
                normalized_row_entropy=float(entropy[active].mean() / np.log(max(2, graph.size(-1))))
                if active.any() else 0., regime_switch_edge_variance=variability)


def lejepa_proxy(pred_loss, sig_weight):
    return float(pred_loss) / sig_weight**.4 if sig_weight > 0 else None


@torch.inference_mode()
def transition_diagnostics(model, x):
    """Retrieve the true future patch among four within-window candidates."""
    if not model.supports_transition:
        return dict(delta_t_shuffle_sensitivity=None, transition_r_at_1=None, transition_candidates=0)
    model.eval()
    p = x.size(1) // model.patch_len
    b, _, c = x.shape
    prefix = max(1, p // 2)
    visible = (torch.arange(p, device=x.device) < prefix).expand(b, c, -1)
    context = model.encode(x, visible, graphs=False)
    target = model.target_latents(model.encode(x, graphs=False))
    positions = torch.arange(prefix, p, device=x.device)[:4]
    true = model.predict(context, positions)
    gaps = positions[:, None] - torch.arange(p, device=x.device)
    shuffled = gaps.roll(1, dims=0) if len(positions) > 1 else -gaps
    permuted = model.predict(context, positions, delta_override=shuffled.expand(b, -1, -1))
    targets = target[:, :, positions]
    distance = (true.unsqueeze(3) - targets.unsqueeze(2)).abs().mean(dim=(1, 4))
    rank_1 = (distance.argmin(-1) == torch.arange(len(positions), device=x.device)).float().mean()
    return dict(delta_t_shuffle_sensitivity=float((permuted - targets).abs().mean()
                                                  - (true - targets).abs().mean()),
                transition_r_at_1=float(rank_1), transition_candidates=len(positions))


def ood_var_linear_probe(train_features, train_targets, test_features, test_targets, *, alpha=None):
    train_features, train_targets, test_features, test_targets = (
        np.asarray(v, dtype=np.float64) for v in (train_features, train_targets, test_features, test_targets))
    if alpha is None:
        alpha = max(1., train_features.shape[1] / 64.)
    ridge = Ridge(alpha=alpha).fit(train_features, train_targets)
    pred = ridge.predict(test_features)
    if test_targets.ndim == 2 and test_targets.shape[1] > 1:
        keep = test_targets.var(axis=0) >= 1e-3
        if keep.any():
            test_targets, pred = test_targets[:, keep], pred[:, keep]
        return float(r2_score(test_targets, pred, multioutput="variance_weighted"))
    return float(r2_score(test_targets, pred))


@torch.inference_mode()
def synthetic_graph_metrics(rep, meta, patch_len):
    if rep["G"] is None:
        return dict(graph_auc=None, lag_mae=None, lag_edge_coverage=None)
    centers = torch.arange(rep["G"].size(1)) * patch_len + patch_len // 2
    truth = meta["adj"][:, centers].cpu()
    graph = rep["G"].cpu()
    off_diagonal = ~torch.eye(graph.size(-1), dtype=torch.bool)
    labels, scores = truth[..., off_diagonal].numpy().ravel(), graph[..., off_diagonal].numpy().ravel()
    auc = float(roc_auc_score(labels, scores)) if np.unique(labels).size == 2 else None
    neighbors = rep["neighbors"].cpu()
    if neighbors.ndim == 3:
        neighbors = neighbors[:, None].expand(-1, len(centers), -1, -1)
    routed = truth.gather(-1, neighbors)
    eligible = routed & (graph.gather(-1, neighbors) > 0)
    true_lags = meta["lags"][:, centers].cpu().gather(-1, neighbors)
    # Negative graph offset selects a past source. Ground truth is in raw samples.
    errors = (-rep["tau_hat"].cpu() * patch_len - true_lags).abs()
    sampled = true_lags.float() / patch_len
    capacity = min(rep.get("lag_window", len(centers) - 1), len(centers) - 1)
    best_grid = sampled.round().clamp_max(capacity).minimum(
        torch.arange(len(centers))[None, :, None, None])
    oracle = (best_grid * patch_len - true_lags).abs()
    count = truth.sum().clamp_min(1)
    return dict(graph_auc=auc, lag_mae=float(errors[eligible].float().mean()) if eligible.any() else None,
                lag_grid_oracle_mae=float(oracle[eligible].mean()) if eligible.any() else None,
                lag_edge_coverage=float(eligible.sum() / count),
                lag_route_coverage=float(routed.sum() / count))


@torch.inference_mode()
def dashboard(model, x, pred_loss, meta=None, ood_score=None):
    model.eval()
    graphs = x.size(-1) <= 100
    if not graphs:
        x = x[:4]
    rep = model.encode(x, graphs=graphs)
    patch_len = model.patch_len
    rows = [rep["h_L1"].mean(1).flatten(0, 1), rep["h_L2"].mean(1).flatten(0, 1),
            rep["S_L3"].flatten(0, 1)]
    regime = (meta["regime"][:, patch_len // 2::patch_len].to(x.device)
              if graphs and meta is not None else None)
    report = {
        space: dict(effective_rank=effective_rank(rep[space]),
                    participation_ratio=participation_ratio(rep[space]))
        for space in ("z_slow", "z_fast")}
    report.update(transition_diagnostics(model, x), gate_health=gate_health(rep["G"], regime),
                  linear_cka={"layers": ["h_L1", "h_L2", "S_L3"],
                              "matrix": [[linear_cka(a, b) for b in rows] for a in rows]},
                  ood_var_linear_probe=ood_score, lejepa_proxy=lejepa_proxy(pred_loss, model.sig_weight
                                              if model.projector is not None else 0.))
    slots = rep.get("S_L3_slots")
    if slots is not None and slots.size(-2) > 1:
        unit = torch.nn.functional.normalize(slots.float(), dim=-1)
        i, j = torch.triu_indices(slots.size(-2), slots.size(-2), offset=1, device=slots.device)
        cosines = (unit @ unit.transpose(-1, -2))[..., i, j]
        report["slot_mean_abs_cos"] = float(cosines.abs().mean().clamp_max(1.))
    if meta is not None:
        if len(model.encoder.stage2):
            rep["lag_window"] = model.encoder.stage2[-1].lag_window
        report.update(synthetic_graph_metrics(rep, meta, patch_len))
    return report
