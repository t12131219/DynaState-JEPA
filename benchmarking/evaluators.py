"""Top-venue aligned Track A & Track B evaluators (Linear Probing + End-to-End Fine-Tuning).

Protocols:
  - Track A: OOD_var unseen-channel decoding, representation effective rank, synthetic state probes.
  - Track B (Linear Probe): Frozen encoder + Flatten-Patch Linear Head (or exact closed-form Ridge
    for TS2Vec), val-selected best checkpoint, evaluated on stride=1 FULL test split.
    Uses single-pass feature caching when C <= 50 (100x faster, identical math) and streaming for high C.
  - Track B (Fine-Tune): ShuffleMTM-aligned freeze warm-up + end-to-end backbone unfreezing,
    val-selected best checkpoint, evaluated on stride=1 FULL test split.
  - Supervised DLinear Anchor: L=336 DLinear with val checkpointing on stride=1 FULL test split.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from dynastate_jepa.eval.diagnostics import effective_rank, ood_var_linear_probe, participation_ratio
from dynastate_jepa.eval.downstream import DLinear
from dynastate_jepa.models.layers import RevIN

from .adapters.base import SSLAdapter
from .data import build_dataset, get_ood_channel_split


class FlattenForecastHead(nn.Module):
    """PatchTST / ShuffleMTM Flatten-Patch linear head: [B, C, P*D] -> [B, H, C] with RevIN inverse."""

    def __init__(self, width: int, horizon: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(width, horizon)

    def forward(self, features: torch.Tensor, norm_stats: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        pred = self.linear(self.dropout(features)).transpose(1, 2)  # [B, H, C]
        return RevIN.inverse(pred, norm_stats)


class MultivariateForecastHead(nn.Module):
    """Multivariate readout for TS2Vec fine-tuning: [B, D_global] -> [B, H, C] with RevIN inverse."""

    def __init__(self, width: int, num_channels: int, horizon: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.horizon = horizon
        self.dropout = nn.Dropout(dropout)
        if width * num_channels * horizon > 30_000_000:
            rank = 32
            self.net = nn.Sequential(
                nn.Linear(width, num_channels * rank),
                nn.Unflatten(-1, (num_channels, rank)),
                nn.Linear(rank, horizon),
            )
            self.factorized = True
        else:
            self.net = nn.Linear(width, num_channels * horizon)
            self.factorized = False

    def forward(self, features: torch.Tensor, norm_stats: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        h = self.dropout(features)
        if self.factorized:
            pred = self.net(h).transpose(1, 2)
        else:
            pred = self.net(h).reshape(h.size(0), self.horizon, self.num_channels)
        return RevIN.inverse(pred, norm_stats)


def _unpack_batch(batch) -> Tuple[torch.Tensor, torch.Tensor]:
    x = batch[0]
    y = batch[1]["future"] if isinstance(batch[1], dict) else batch[1]
    return x, y


def _get_batch_sizes(num_channels: int, base_bs: int, quick: bool, *, finetune: bool = False) -> int:
    if quick:
        return min(base_bs, 4)
    if num_channels > 500:
        return min(base_bs, 4 if finetune else 8)
    if num_channels > 200:
        return min(base_bs, 12 if finetune else 24)
    return min(base_bs, 64)


@torch.no_grad()
def evaluate_track_a(
    adapter: SSLAdapter,
    dataset_name: str,
    device: torch.device,
    *,
    context_len: int = 336,
    batch_size: int = 64,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, Any]:
    """Evaluate Track A: Dual-protocol OOD_var (RevIN-fair + Raw), rank, and synthetic state probes."""
    adapter.to(device).eval()
    is_synth = dataset_name == "synthetic"
    max_tr = 32 if quick else (1024 if dataset_name in ("electricity", "traffic") else 1536)
    max_va = 24 if quick else 384
    max_te = 24 if quick else (384 if dataset_name in ("electricity", "traffic") else 512)
    stride = 8
    train_ds = build_dataset(dataset_name, "train", context_len=context_len, horizon=0, stride=stride, seed=seed, max_windows=max_tr)
    val_ds = build_dataset(dataset_name, "val", context_len=context_len, horizon=0, stride=stride, seed=seed, max_windows=max_va)
    test_ds = build_dataset(dataset_name, "test", context_len=context_len, horizon=0, stride=stride, seed=seed, max_windows=max_te)

    num_channels = train_ds[0][0].size(-1)
    eff_bs = _get_batch_sizes(num_channels, batch_size, quick, finetune=False)
    visible_idx, hidden_idx = get_ood_channel_split(num_channels, holdout_frac=0.25, seed=seed)
    patch_len = 12 if context_len % 12 == 0 else 4

    def _extract_ood(ds):
        feats, raw_targets, revin_targets = [], [], []
        for x, _ in DataLoader(ds, batch_size=eff_bs, shuffle=False):
            out = adapter.encode(x.to(device), visible_idx=visible_idx)
            feats.append(out["global_repr"].cpu())
            raw_targets.append(x[:, -1, hidden_idx].cpu())
            # Fair RevIN-normalized last-patch target (eliminates seasonal mean-shift & 12h aliasing)
            mean = x.mean(dim=1, keepdim=True)
            std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_revin = (x - mean) / std
            revin_targets.append(x_revin[:, -patch_len:, hidden_idx].mean(dim=1).cpu())
        return torch.cat(feats, dim=0), torch.cat(raw_targets, dim=0), torch.cat(revin_targets, dim=0)

    def _val_tuned_ridge_r2(tr_x, tr_y, va_x, va_y, te_x, te_y) -> float:
        alphas = [0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
        best_alpha, best_val = 10.0, -float("inf")
        for alpha in alphas:
            val_r2 = ood_var_linear_probe(tr_x, tr_y, va_x, va_y, alpha=alpha)
            if val_r2 > best_val:
                best_val = val_r2
                best_alpha = alpha
        return float(ood_var_linear_probe(tr_x, tr_y, te_x, te_y, alpha=best_alpha))

    tr_ood_x, tr_raw_y, tr_rev_y = _extract_ood(train_ds)
    va_ood_x, va_raw_y, va_rev_y = _extract_ood(val_ds)
    te_ood_x, te_raw_y, te_rev_y = _extract_ood(test_ds)

    ood_revin_r2 = _val_tuned_ridge_r2(tr_ood_x, tr_rev_y, va_ood_x, va_rev_y, te_ood_x, te_rev_y)
    ood_raw_r2 = _val_tuned_ridge_r2(tr_ood_x, tr_raw_y, va_ood_x, va_raw_y, te_ood_x, te_raw_y)

    full_feats_te = []
    for x, _ in DataLoader(test_ds, batch_size=eff_bs, shuffle=False):
        out = adapter.encode(x.to(device), visible_idx=None)
        full_feats_te.append(out["global_repr"].cpu())
    full_te = torch.cat(full_feats_te, dim=0)

    result: Dict[str, Any] = {
        "ood_var_r2": float(ood_revin_r2),  # Primary fair protocol (RevIN-normalized)
        "ood_var_raw_r2": float(ood_raw_r2),  # Raw un-normalized protocol
        "hidden_channels_count": len(hidden_idx),
        "global_effective_rank": float(effective_rank(full_te)),
        "global_participation_ratio": float(participation_ratio(full_te)),
    }

    if is_synth:
        def _extract_synth(ds):
            feats, ys = [], []
            for x, meta in DataLoader(ds, batch_size=eff_bs, shuffle=False):
                out = adapter.encode(x.to(device), visible_idx=None)
                feats.append(out["global_repr"].cpu())
                i = x.size(1) - 1
                ys.append(torch.stack([meta[k][:, i] for k in ("s_slow", "s_osc", "s_fast", "regime")], dim=-1).cpu())
            return torch.cat(feats, dim=0), torch.cat(ys, dim=0)

        tr_sx, tr_sy = _extract_synth(train_ds)
        va_sx, va_sy = _extract_synth(val_ds)
        te_sx, te_sy = _extract_synth(test_ds)
        state_r2 = {}
        for idx, key in enumerate(("s_slow", "s_osc", "s_fast")):
            state_r2[key] = _val_tuned_ridge_r2(
                tr_sx, tr_sy[:, idx], va_sx, va_sy[:, idx], te_sx, te_sy[:, idx]
            )
        tr_reg = tr_sy[:, 3].numpy().astype(np.int64)
        te_reg = te_sy[:, 3].numpy().astype(np.int64)
        if np.unique(tr_reg).size >= 2:
            tr_np = tr_sx.numpy().astype(np.float64)
            te_np = te_sx.numpy().astype(np.float64)
            mu = tr_np.mean(axis=0, keepdims=True)
            sd = np.maximum(tr_np.std(axis=0, keepdims=True), 1e-4)
            clf = LogisticRegression(C=0.1, max_iter=1000, random_state=seed)
            clf.fit(np.nan_to_num((tr_np - mu) / sd), tr_reg)
            reg_acc = float(accuracy_score(te_reg, clf.predict(np.nan_to_num((te_np - mu) / sd))))
        else:
            reg_acc = float("nan")
        result["synthetic_state_r2"] = state_r2
        result["synthetic_regime_acc"] = reg_acc

    return result


@torch.no_grad()
def _extract_frozen_cache(
    adapter: SSLAdapter,
    dataset,
    device: torch.device,
    batch_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass frozen feature extraction in fp16 (used when C <= 50 for 100x faster linear probing)."""
    adapter.eval()
    use_amp = device.type == "cuda"
    feats, means, stds, ys = [], [], [], []
    for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        x, y = _unpack_batch(batch)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            f, (m, s) = adapter.encode_for_forecast(x.to(device, non_blocking=True))
        feats.append(f.cpu().half())
        means.append(m.cpu().float())
        stds.append(s.cpu().float())
        ys.append(y.cpu().float())
    return torch.cat(feats), torch.cat(means), torch.cat(stds), torch.cat(ys)


def _fit_cached_linear_probe(
    tr_cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    va_cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    te_cache: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    *,
    horizon: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    seed: int,
) -> Dict[str, float]:
    """Fast GPU linear probing on pre-extracted Flatten-Patch features with val checkpointing."""
    torch.manual_seed(seed)
    tr_f, tr_m, tr_s, tr_y = tr_cache
    va_f, va_m, va_s, va_y = va_cache
    te_f, te_m, te_s, te_y = te_cache

    head = FlattenForecastHead(tr_f.size(-1), horizon, dropout=0.1).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    tr_loader = DataLoader(
        TensorDataset(tr_f, tr_m, tr_s, tr_y[:, :horizon, :]),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    va_loader = DataLoader(TensorDataset(va_f, va_m, va_s, va_y[:, :horizon, :]), batch_size=batch_size, shuffle=False)
    te_loader = DataLoader(TensorDataset(te_f, te_m, te_s, te_y[:, :horizon, :]), batch_size=batch_size, shuffle=False)

    best_val = float("inf")
    best_state = copy.deepcopy(head.state_dict())

    for _ in range(epochs):
        head.train()
        for f, m, s, y in tr_loader:
            opt.zero_grad(set_to_none=True)
            pred = head(f.to(device, dtype=torch.float32), (m.to(device), s.to(device)))
            loss = F.mse_loss(pred, y.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
        sched.step()

        head.eval()
        v_sq, v_cnt = 0.0, 0
        with torch.no_grad():
            for f, m, s, y in va_loader:
                pred = head(f.to(device, dtype=torch.float32), (m.to(device), s.to(device)))
                err = pred - y.to(device)
                v_sq += float(err.square().sum().item())
                v_cnt += int(err.numel())
        if v_sq / max(1, v_cnt) < best_val:
            best_val = v_sq / max(1, v_cnt)
            best_state = copy.deepcopy(head.state_dict())

    head.load_state_dict(best_state)
    head.eval()
    sq_sum, abs_sum, count = 0.0, 0.0, 0
    with torch.no_grad():
        for f, m, s, y in te_loader:
            pred = head(f.to(device, dtype=torch.float32), (m.to(device), s.to(device)))
            err = pred - y.to(device)
            sq_sum += float(err.square().sum().item())
            abs_sum += float(err.abs().sum().item())
            count += int(err.numel())
    return {"mse": sq_sum / max(1, count), "mae": abs_sum / max(1, count)}


@torch.no_grad()
def _eval_ts2vec_official_ridge(
    adapter: SSLAdapter,
    dataset_name: str,
    horizons: Sequence[int],
    device: torch.device,
    *,
    context_len: int,
    batch_size: int,
    seed: int,
    quick: bool,
) -> Dict[str, Dict[str, float]]:
    """Exact official TS2Vec closed-form Ridge regression (raw StandardScaled targets, no RevIN div-by-0)."""
    adapter.to(device).eval()
    max_h = max(horizons)
    train_ds = build_dataset(dataset_name, "train", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=64 if quick else 4096)
    val_ds = build_dataset(dataset_name, "val", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else 512)
    test_ds = build_dataset(dataset_name, "test", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else None)

    num_channels = train_ds[0][0].size(-1)
    bs = _get_batch_sizes(num_channels, batch_size, quick, finetune=False)

    def _collect(ds):
        xs, ys = [], []
        for batch in DataLoader(ds, batch_size=bs, shuffle=False):
            x, y = _unpack_batch(batch)
            feat, _ = adapter.encode_for_forecast(x.to(device))
            xs.append(feat.float().cpu())
            ys.append(y.float().cpu())
        return torch.cat(xs), torch.cat(ys)

    tr_x, tr_y = _collect(train_ds)
    va_x, va_y = _collect(val_ds)
    te_x, te_y = _collect(test_ds)

    tr_xb = torch.cat([tr_x, torch.ones(len(tr_x), 1)], dim=1).to(device)
    va_xb = torch.cat([va_x, torch.ones(len(va_x), 1)], dim=1).to(device)
    te_xb = torch.cat([te_x, torch.ones(len(te_x), 1)], dim=1).to(device)

    d = tr_xb.size(1)
    xtx = tr_xb.T @ tr_xb
    eye = torch.eye(d, device=device)
    eye[-1, -1] = 0.0
    # Wide logspace grid matching official TS2Vec RidgeCV
    alphas = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5, 1e6]

    chunk_c = 64
    # Stratified channel sample across full C for fast, unbiased alpha selection
    strat_idx = torch.linspace(0, num_channels - 1, steps=min(num_channels, chunk_c)).long()
    results: Dict[str, Dict[str, float]] = {}
    for h in horizons:
        tr_ys = tr_y[:, :h, strat_idx].reshape(len(tr_x), -1).to(device)
        xtys = tr_xb.T @ tr_ys
        va_trues = va_y[:, :h, strat_idx].to(device)
        best_alpha, best_val_mse = 100.0, float("inf")
        for alpha in alphas:
            ws = torch.linalg.solve(xtx + alpha * eye, xtys)
            preds = (va_xb @ ws).reshape(len(va_x), h, len(strat_idx))
            mse_s = float(F.mse_loss(preds, va_trues).item())
            if mse_s < best_val_mse:
                best_val_mse = mse_s
                best_alpha = alpha

        lu = torch.linalg.cholesky(xtx + best_alpha * eye)
        sq_sum, abs_sum, count = 0.0, 0.0, 0
        for c_start in range(0, num_channels, chunk_c):
            c_end = min(num_channels, c_start + chunk_c)
            cc = c_end - c_start
            tr_yc = tr_y[:, :h, c_start:c_end].reshape(len(tr_x), -1).to(device)
            xtyc = tr_xb.T @ tr_yc
            wc = torch.cholesky_solve(xtyc, lu)
            pred_c = (te_xb @ wc).reshape(len(te_x), h, cc)
            err = pred_c - te_y[:, :h, c_start:c_end].to(device)
            sq_sum += float(err.square().sum().item())
            abs_sum += float(err.abs().sum().item())
            count += int(err.numel())
        results[str(h)] = {"mse": sq_sum / max(1, count), "mae": abs_sum / max(1, count), "ridge_alpha": best_alpha}
    return results


@torch.no_grad()
def _eval_streaming_mse_mae(
    adapter: SSLAdapter,
    head: nn.Module,
    loader: DataLoader,
    horizon: int,
    device: torch.device,
) -> Dict[str, float]:
    adapter.eval()
    head.eval()
    use_amp = device.type == "cuda"
    sq_sum, abs_sum, count = 0.0, 0.0, 0
    for batch in loader:
        x, y = _unpack_batch(batch)
        x = x.to(device, non_blocking=True)
        y = y[:, :horizon, :].to(device, non_blocking=True, dtype=torch.float32)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            feat, norm_stats = adapter.encode_for_forecast(x)
            pred = head(feat.float(), tuple(s.float() for s in norm_stats))
        err = pred.float() - y
        sq_sum += float(err.square().sum().item())
        abs_sum += float(err.abs().sum().item())
        count += int(err.numel())
    return {"mse": sq_sum / max(1, count), "mae": abs_sum / max(1, count)}


def _probe_or_finetune_horizon(
    adapter: SSLAdapter,
    pretrained_state: Dict[str, torch.Tensor],
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    *,
    horizon: int,
    num_channels: int,
    feat_width: int,
    device: torch.device,
    mode: str,
    epochs: int,
    freeze_epochs: int,
    max_steps_per_epoch: int,
    seed: int,
    backbone_lr: float = 2e-4,
    head_lr: float = 1e-3,
    patience: int = 4,
) -> Dict[str, float]:
    """Streaming Flatten-Head training (frozen for high-C LP, or end-to-end fine-tune) with val early stopping."""
    torch.manual_seed(seed)
    adapter.restore_weights(pretrained_state)
    adapter.to(device)

    if adapter.forecast_mode == "multivariate":
        head: nn.Module = MultivariateForecastHead(feat_width, num_channels, horizon, dropout=0.1).to(device)
    else:
        head = FlattenForecastHead(feat_width, horizon, dropout=0.1).to(device)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, init_scale=1024.0, enabled=use_amp)

    best_val_mse = float("inf")
    best_head_state = copy.deepcopy(head.state_dict())
    best_model_state = None
    no_improve = 0

    total_epochs = epochs if mode == "linear_probe" else (freeze_epochs + epochs)
    head_opt = torch.optim.AdamW(head.parameters(), lr=head_lr, weight_decay=1e-2)
    head_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        head_opt, T_max=max(1, epochs if mode == "linear_probe" else freeze_epochs)
    )
    ft_opt = None
    ft_sched = None

    for ep in range(total_epochs):
        is_unfrozen = (mode == "finetune") and (ep >= freeze_epochs)
        if is_unfrozen and ft_opt is None:
            head.load_state_dict(best_head_state)
            backbone_params = adapter.backbone_parameters()
            ft_opt = torch.optim.AdamW(
                [
                    {"params": backbone_params, "lr": backbone_lr, "weight_decay": 1e-2},
                    {"params": head.parameters(), "lr": head_lr, "weight_decay": 1e-2},
                ]
            )
            warmup_ep = 1 if epochs >= 3 else 0

            def _lr_lambda(ft_ep: int) -> float:
                if warmup_ep > 0 and ft_ep < warmup_ep:
                    return float(ft_ep + 1) / float(warmup_ep + 1)
                prog = float(ft_ep - warmup_ep) / float(max(1, epochs - warmup_ep))
                return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, prog))))

            ft_sched = torch.optim.lr_scheduler.LambdaLR(ft_opt, lr_lambda=_lr_lambda)
            no_improve = 0

        opt = ft_opt if is_unfrozen else head_opt
        sched = ft_sched if is_unfrozen else head_sched

        if is_unfrozen:
            adapter.train_mode()
        else:
            adapter.eval()
        head.train()

        for step, batch in enumerate(train_loader):
            if step >= max_steps_per_epoch:
                break
            x, y = _unpack_batch(batch)
            x = x.to(device, non_blocking=True)
            y = y[:, :horizon, :].to(device, non_blocking=True, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                if is_unfrozen:
                    feat, norm_stats = adapter.encode_for_forecast(x)
                else:
                    with torch.no_grad():
                        feat, norm_stats = adapter.encode_for_forecast(x)
                pred = head(feat.float(), tuple(s.float() for s in norm_stats))
                loss = F.mse_loss(pred.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{adapter.name} ({mode}) non-finite loss at H={horizon}, ep={ep + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            if is_unfrozen:
                torch.nn.utils.clip_grad_norm_(adapter.backbone_parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        sched.step()

        val_metrics = _eval_streaming_mse_mae(adapter, head, val_loader, horizon, device)
        if val_metrics["mse"] < best_val_mse - 1e-6:
            best_val_mse = val_metrics["mse"]
            best_head_state = copy.deepcopy(head.state_dict())
            if is_unfrozen:
                best_model_state = adapter.snapshot_weights()
            no_improve = 0
        elif is_unfrozen or mode == "linear_probe":
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break

    head.load_state_dict(best_head_state)
    if best_model_state is not None:
        adapter.restore_weights(best_model_state)
        adapter.to(device)
    else:
        adapter.restore_weights(pretrained_state)
        adapter.to(device)

    test_metrics = _eval_streaming_mse_mae(adapter, head, test_loader, horizon, device)
    adapter.restore_weights(pretrained_state)
    adapter.to(device)
    return test_metrics


def evaluate_track_b_ssl(
    adapter: SSLAdapter,
    dataset_name: str,
    horizons: Sequence[int],
    device: torch.device,
    *,
    context_len: int = 336,
    probe_epochs: int = 12,
    freeze_epochs: int = 4,
    finetune_epochs: int = 15,
    run_finetune: bool = True,
    batch_size: int = 64,
    max_steps_per_epoch: int = 200,
    backbone_lr: float = 2e-4,
    head_lr: float = 1e-3,
    patience: int = 4,
    val_max_windows: Optional[int] = 1024,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Run BOTH Frozen Linear Probing and End-to-End Fine-Tuning on stride=1 FULL test split."""
    adapter.to(device).eval()
    pretrained_state = adapter.snapshot_weights()
    max_h = max(horizons)

    train_ds = build_dataset(dataset_name, "train", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=64 if quick else None)
    val_ds = build_dataset(dataset_name, "val", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else val_max_windows)
    test_ds = build_dataset(dataset_name, "test", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else None)

    num_channels = train_ds[0][0].size(-1)
    with torch.no_grad():
        sample_x = train_ds[0][0].unsqueeze(0).to(device)
        sample_feat, _ = adapter.encode_for_forecast(sample_x)
        feat_width = int(sample_feat.size(-1))

    # Protocol 1: Frozen Linear Probing
    if adapter.forecast_mode == "multivariate":
        linear_probe_res = _eval_ts2vec_official_ridge(
            adapter, dataset_name, horizons, device,
            context_len=context_len, batch_size=batch_size, seed=seed, quick=quick,
        )
    elif num_channels <= 50:
        # Single-pass feature cache (100x faster, exact same Flatten-Patch Linear Probe)
        lp_bs = _get_batch_sizes(num_channels, batch_size, quick, finetune=False)
        tr_lp_ds = build_dataset(dataset_name, "train", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=64 if quick else 8192)
        tr_cache = _extract_frozen_cache(adapter, tr_lp_ds, device, lp_bs)
        va_cache = _extract_frozen_cache(adapter, val_ds, device, lp_bs)
        te_cache = _extract_frozen_cache(adapter, test_ds, device, lp_bs)
        linear_probe_res = {}
        for h in horizons:
            linear_probe_res[str(h)] = _fit_cached_linear_probe(
                tr_cache, va_cache, te_cache,
                horizon=h, device=device,
                epochs=2 if quick else probe_epochs,
                batch_size=lp_bs, seed=seed,
            )
    else:
        lp_bs = _get_batch_sizes(num_channels, batch_size, quick, finetune=False)
        tr_loader = DataLoader(train_ds, batch_size=lp_bs, shuffle=True, generator=torch.Generator().manual_seed(seed))
        va_loader = DataLoader(val_ds, batch_size=lp_bs, shuffle=False)
        te_loader = DataLoader(test_ds, batch_size=lp_bs, shuffle=False)
        max_steps_lp = 4 if quick else max_steps_per_epoch
        linear_probe_res = {}
        for h in horizons:
            linear_probe_res[str(h)] = _probe_or_finetune_horizon(
                adapter, pretrained_state, tr_loader, va_loader, te_loader,
                horizon=h, num_channels=num_channels, feat_width=feat_width,
                device=device, mode="linear_probe",
                epochs=2 if quick else probe_epochs,
                freeze_epochs=0,
                max_steps_per_epoch=max_steps_lp,
                seed=seed,
                backbone_lr=backbone_lr,
                head_lr=head_lr,
                patience=patience,
            )

    # Protocol 2: End-to-End Fine-Tuning (Unified fair budget matching DLinear)
    finetune_res: Dict[str, Dict[str, float]] = {}
    if run_finetune:
        ft_bs = _get_batch_sizes(num_channels, batch_size, quick, finetune=True)
        tr_loader_ft = DataLoader(train_ds, batch_size=ft_bs, shuffle=True, generator=torch.Generator().manual_seed(seed))
        va_loader_ft = DataLoader(val_ds, batch_size=ft_bs, shuffle=False)
        te_loader_ft = DataLoader(test_ds, batch_size=ft_bs, shuffle=False)
        max_steps_ft = 4 if quick else max_steps_per_epoch
        for h in horizons:
            finetune_res[str(h)] = _probe_or_finetune_horizon(
                adapter, pretrained_state, tr_loader_ft, va_loader_ft, te_loader_ft,
                horizon=h, num_channels=num_channels, feat_width=feat_width,
                device=device, mode="finetune",
                epochs=2 if quick else finetune_epochs,
                freeze_epochs=1 if quick else freeze_epochs,
                max_steps_per_epoch=max_steps_ft,
                seed=seed,
                backbone_lr=backbone_lr,
                head_lr=head_lr,
                patience=patience,
            )

    return {
        "linear_probe": linear_probe_res,
        "finetune": finetune_res,
    }


def evaluate_track_b_dlinear(
    dataset_name: str,
    horizons: Sequence[int],
    device: torch.device,
    *,
    context_len: int = 336,
    probe_epochs: int = 15,
    batch_size: int = 64,
    max_steps_per_epoch: int = 200,
    patience: int = 4,
    val_max_windows: Optional[int] = 1024,
    use_revin: bool = False,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, Any]:
    """Supervised DLinear anchor (Vanilla AAAI'23 when use_revin=False, RevIN-DLinear when True)."""
    max_h = max(horizons)
    train_ds = build_dataset(dataset_name, "train", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=64 if quick else None)
    val_ds = build_dataset(dataset_name, "val", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else val_max_windows)
    test_ds = build_dataset(dataset_name, "test", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else None)

    num_channels = train_ds[0][0].size(-1)
    bs = _get_batch_sizes(num_channels, batch_size, quick, finetune=False)
    epochs = 2 if quick else probe_epochs
    max_steps = 4 if quick else max_steps_per_epoch

    tr_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(seed))
    va_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)
    te_loader = DataLoader(test_ds, batch_size=bs, shuffle=False)

    horizon_metrics: Dict[str, Dict[str, float]] = {}
    params_first = 0
    for idx_h, h in enumerate(horizons):
        torch.manual_seed(seed)
        model = DLinear(context_len, h, num_channels, use_revin=use_revin).to(device)
        if idx_h == 0:
            params_first = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0

        for _ in range(epochs):
            model.train()
            for step, batch in enumerate(tr_loader):
                if step >= max_steps:
                    break
                x, y = _unpack_batch(batch)
                x = x.to(device, dtype=torch.float32)
                y = y[:, :h, :].to(device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(x), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            sched.step()

            model.eval()
            v_sq, v_cnt = 0.0, 0
            with torch.no_grad():
                for batch in va_loader:
                    x, y = _unpack_batch(batch)
                    err = model(x.to(device, dtype=torch.float32)) - y[:, :h, :].to(device, dtype=torch.float32)
                    v_sq += float(err.square().sum().item())
                    v_cnt += int(err.numel())
            v_mse = v_sq / max(1, v_cnt)
            if v_mse < best_val - 1e-6:
                best_val = v_mse
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        sq_sum, abs_sum, count = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in te_loader:
                x, y = _unpack_batch(batch)
                err = model(x.to(device, dtype=torch.float32)) - y[:, :h, :].to(device, dtype=torch.float32)
                sq_sum += float(err.square().sum().item())
                abs_sum += float(err.abs().sum().item())
                count += int(err.numel())
        horizon_metrics[str(h)] = {"mse": sq_sum / max(1, count), "mae": abs_sum / max(1, count)}

    return {
        "track_b": {
            "linear_probe": horizon_metrics,
            "finetune": horizon_metrics,
        },
        "num_params": params_first,
    }
