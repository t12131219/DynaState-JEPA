"""Frozen state probes and supervised lightweight forecasting readouts."""

import math

import torch
from sklearn.metrics import r2_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .diagnostics import ood_var_linear_probe
from ..models.layers import AttentivePMA, LegacyAttentivePMA, MovingAvgDecomp, RevIN


class AttentiveProbe(nn.Module):
    def __init__(self, width, outputs=6, *, legacy_pma=False):
        super().__init__()
        self.pool = LegacyAttentivePMA(width) if legacy_pma else AttentivePMA(width)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(width, outputs)

    def forward(self, x):
        pooled = self.pool(x, torch.ones_like(x[..., 0], dtype=torch.bool))
        return self.head(self.dropout(pooled))


class MeanPool(nn.Module):
    def __init__(self, width, outputs=6):
        super().__init__()
        self.head = nn.Linear(width, outputs)

    def forward(self, x):
        return self.head(x.mean(1))


class DLinear(nn.Module):
    def __init__(self, seq_len, pred_len, channels, *, use_revin: bool = True):
        super().__init__()
        self.use_revin = bool(use_revin)
        self.revin = RevIN() if self.use_revin else None
        self.decomp = MovingAvgDecomp()
        self.trend = nn.Linear(seq_len, pred_len)
        self.seasonal = nn.Linear(seq_len, pred_len)

    def forward(self, x):
        if self.revin is not None:
            x, stats = self.revin(x)
            trend, seasonal = self.decomp(x.transpose(1, 2))
            return self.revin.inverse((self.trend(trend) + self.seasonal(seasonal)).transpose(1, 2), stats)
        trend, seasonal = self.decomp(x.transpose(1, 2))
        return (self.trend(trend) + self.seasonal(seasonal)).transpose(1, 2)


class PatchTSTSup(nn.Module):
    """Supervised PatchTST (Nie et al., ICLR 2023) channel-independent forecasting reference."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channels: int,
        *,
        patch_len: int = 12,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.num_patches = seq_len // patch_len
        self.revin = RevIN()
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=e_layers)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.num_patches * d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm, stats = self.revin(x)
        b, t, c = x_norm.shape
        patches = x_norm[:, : self.num_patches * self.patch_len, :].transpose(1, 2).reshape(
            b * c, self.num_patches, self.patch_len
        )
        h = self.norm(self.encoder(self.patch_embed(patches) + self.pos_embed))
        pred = self.head(self.dropout(h.flatten(1))).reshape(b, c, self.pred_len).transpose(1, 2)
        return self.revin.inverse(pred, stats)


class iTransformerSup(nn.Module):
    """Supervised iTransformer (Liu et al., ICLR 2024) inverted variate-attention forecasting reference."""

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        channels: int,
        *,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 3,
        d_ff: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.revin = RevIN()
        self.variate_embed = nn.Linear(seq_len, d_model)
        self.embed_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=e_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm, stats = self.revin(x)
        # Invert: treat each variate's entire lookback sequence as a token [B, C, d_model]
        tokens = self.embed_drop(self.variate_embed(x_norm.transpose(1, 2)))
        h = self.norm(self.encoder(tokens))
        pred = self.head(h).transpose(1, 2)  # [B, pred_len, C]
        return self.revin.inverse(pred, stats)


def _fit(head, dataset, device, objective, epochs, batch_size, lr, seed):
    head.to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        head.train()
        for *inputs, y in loader:
            opt.zero_grad(set_to_none=True)
            pred = head(*(x.to(device) for x in inputs))
            loss = objective(pred, y.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite downstream training loss")
            loss.backward()
            opt.step()
        scheduler.step()
    return head.eval()


@torch.no_grad()
def _state_features(model, dataset, device, batch_size, latent, hidden=None):
    states, labels = [], []
    for x, meta in DataLoader(dataset, batch_size=batch_size):
        x = x.to(device)
        visible = None
        if hidden is not None:
            visible = torch.ones((len(x), x.size(-1), x.size(1) // model.patch_len),
                                 device=device, dtype=torch.bool)
            visible[:, hidden] = False
        rep = model.encode(x, visible, graphs=False)
        if latent:
            inputs = torch.cat((rep["S_L3"], rep["z_slow"].mean(1),
                                rep["h_L1"].mean(1), rep["h_L2"].mean(1)), dim=-1)
            i = x.size(1) - 1
            target = torch.stack([meta[k][:, i] for k in ("s_slow", "s_osc", "s_fast", "regime")], -1)
        else:
            slots = rep.get("S_L3_slots")
            if slots is not None and slots.size(-2) > 1:
                inputs = torch.cat((slots[:, -1].flatten(-2),
                                    rep["S_global_slots"].flatten(-2)), dim=-1)
            else:
                inputs = torch.cat((rep["S_L3"][:, -1], rep["S_global"]), dim=-1)
            target = x[:, -1, hidden]
        states.append(inputs.cpu())
        labels.append(target.cpu())
    return torch.cat(states), torch.cat(labels)


def evaluate_ood(model, train, test, device, batch_size=32, seed=42):
    model.eval()
    channels = train[0][0].size(-1)
    if channels < 2:
        return {"r2": None, "hidden_channels": []}
    if channels > 100:
        batch_size = min(batch_size, 4)
    hidden = torch.randperm(channels, generator=torch.Generator().manual_seed(seed))[:max(1, round(channels * .25))]
    tr_x, tr_y = _state_features(model, train, device, batch_size, False, hidden)
    te_x, te_y = _state_features(model, test, device, batch_size, False, hidden)
    ridge_options = {"alpha": 1.} if getattr(model, "legacy_pma", False) else {}
    return {"r2": ood_var_linear_probe(tr_x, tr_y, te_x, te_y, **ridge_options),
            "hidden_channels": hidden.tolist()}


def evaluate_state(model, train, test, device, batch_size=32, epochs=10, seed=42):
    model.eval()
    tr_x, tr_y = _state_features(model, train, device, batch_size, True)
    te_x, te_y = _state_features(model, test, device, batch_size, True)
    results = {}
    names = ("s_slow", "s_osc", "s_fast")
    target_mean = tr_y[:, :3].mean(0)
    target_std = tr_y[:, :3].std(0, unbiased=False)
    target_scale = torch.where(target_std > 0, target_std, 1.)
    scaled_targets = torch.cat(((tr_y[:, :3] - target_mean) / target_scale, tr_y[:, 3:]), dim=-1)

    def objective(pred, y):
        return F.mse_loss(pred[:, :3], y[:, :3]) + F.cross_entropy(pred[:, 3:], y[:, 3].long())

    for name in ("attentive_probe", "mean_pool"):
        width = tr_x.size(-1)
        probe = (AttentiveProbe(width, legacy_pma=getattr(model, "legacy_pma", False))
                 if name == "attentive_probe" else MeanPool(width))
        head = _fit(probe, TensorDataset(tr_x, scaled_targets), device, objective, epochs,
                    batch_size, .003, seed)
        with torch.no_grad():
            pred = torch.cat([head(x.to(device)).cpu() for x in te_x.split(batch_size)])
        scores = r2_score(te_y[:, :3], pred[:, :3] * target_scale + target_mean, multioutput="raw_values")
        results[name] = {key: float(score) for key, score in zip(names, scores)}
        results[name]["regime_accuracy"] = float((pred[:, 3:].argmax(-1) == te_y[:, 3]).float().mean())
    tr_state, te_state = (x[..., :model.d_slow] for x in (tr_x, te_x))
    tr_ridge, te_ridge = (torch.cat((x[:, -1], x.mean(1)), dim=-1) for x in (tr_state, te_state))
    results["state_ridge"] = {name: ood_var_linear_probe(
        tr_ridge, tr_y[:, index], te_ridge, te_y[:, index], alpha=1.)
        for index, name in enumerate(names)}
    results["ood_var"] = evaluate_ood(model, train, test, device, batch_size, seed)
    return results


class ForecastHead(nn.Module):
    def __init__(self, width, pred_len):
        super().__init__()
        self.linear = nn.Linear(width, pred_len)

    def forward(self, features, mean, scale, future=None):
        if future is not None:
            features = torch.cat((features, future), dim=-1)
        return RevIN.inverse(self.linear(features).transpose(1, 2), (mean, scale))


@torch.no_grad()
def _forecast_features(model, dataset, device, batch_size, pred_len):
    result = None
    start = 0
    for x, y in DataLoader(dataset, batch_size=batch_size):
        x = x.to(device)
        rep = model.encode(x, graphs=False)
        p = x.size(1) // model.patch_len
        positions = torch.arange(p, p + math.ceil(pred_len / model.patch_len), device=device)
        future = model.predict(rep, positions).flatten(2)
        last = torch.cat((rep["h_L1"][:, :, -1], rep["h_L2"][:, :, -1]), dim=-1)
        mean = torch.cat((rep["h_L1"].mean(2), rep["h_L2"].mean(2)), dim=-1)
        values = (last, mean, *rep["norm_stats"], x, y, future)
        if result is None:
            result = [torch.empty((len(dataset), *v.shape[1:]), dtype=v.dtype) for v in values]
        end = start + len(x)
        for cache, value in zip(result, values):
            cache[start:end].copy_(value)
        start = end
    return result


def evaluate_forecasting(model, train, test, device, batch_size=32, epochs=10, seed=42):
    model.eval()
    context, future = train[0]
    pred_len = len(future)
    if not pred_len:
        raise ValueError("Forecasting requires pred_len > 0")
    if context.size(-1) > 100:
        batch_size = min(batch_size, 4)
    tr = _forecast_features(model, train, device, batch_size, pred_len)
    te = _forecast_features(model, test, device, batch_size, pred_len)
    results = {}
    future_width = tr[6].size(-1)
    for name, indices, head in (
        ("last_step_enc_pred_concat", (0, 2, 3, 6), ForecastHead(tr[0].size(-1) + future_width, pred_len)),
        ("time_mean_pool", (1, 2, 3, 6), ForecastHead(tr[1].size(-1) + future_width, pred_len)),
        ("dlinear", (4,), DLinear(len(context), pred_len, context.size(-1))),
    ):
        head = _fit(head, TensorDataset(*(tr[i] for i in (*indices, 5))), device, F.mse_loss,
                    epochs, batch_size, .003, seed)
        square, absolute, count = 0., 0., 0
        with torch.no_grad():
            for *inputs, y in DataLoader(TensorDataset(*(te[i] for i in (*indices, 5))), batch_size=batch_size):
                error = head(*(x.to(device) for x in inputs)).cpu() - y
                square += error.square().sum().item()
                absolute += error.abs().sum().item()
                count += error.numel()
        results[name] = dict(mse=square / count, mae=absolute / count)
    return results
