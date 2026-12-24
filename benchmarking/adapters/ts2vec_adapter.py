"""Self-contained TS2Vec (AAAI 2022) adapter (output_dims=320, exact official Ridge protocol)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .base import SSLAdapter, apply_channel_mask, revin_normalize


class SamePadConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        self.receptive_field = (kernel_size - 1) * dilation + 1
        padding = self.receptive_field // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.remove = 1 if self.receptive_field % 2 == 0 else 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.remove > 0:
            out = out[:, :, : -self.remove]
        return out


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, final: bool = False) -> None:
        super().__init__()
        self.conv1 = SamePadConv(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv2 = SamePadConv(out_channels, out_channels, kernel_size, dilation=dilation)
        self.projector = nn.Conv1d(in_channels, out_channels, 1) if (in_channels != out_channels or final) else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.projector is None else self.projector(x)
        x = F.gelu(x)
        x = self.conv1(x)
        x = F.gelu(x)
        x = self.conv2(x)
        return x + residual


class DilatedConvEncoder(nn.Module):
    def __init__(self, in_channels: int, channels: List[int], kernel_size: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            *[
                ConvBlock(
                    channels[i - 1] if i > 0 else in_channels,
                    channels[i],
                    kernel_size=kernel_size,
                    dilation=2 ** i,
                    final=(i == len(channels) - 1),
                )
                for i in range(len(channels))
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TS2VecEncoder(nn.Module):
    def __init__(
        self,
        input_dims: int,
        output_dims: int = 320,
        hidden_dims: int = 64,
        depth: int = 10,
    ) -> None:
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.input_fc = nn.Linear(input_dims, hidden_dims)
        self.feature_extractor = DilatedConvEncoder(
            hidden_dims,
            [hidden_dims] * depth + [output_dims],
            kernel_size=3,
        )
        self.repr_dropout = nn.Dropout(p=0.1)

    def forward(self, x: torch.Tensor, mask: bool = False, block_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.input_fc(x)
        if block_mask is not None:
            x = x.masked_fill(block_mask.unsqueeze(-1), 0.0)
        elif mask and self.training:
            b, l, _ = x.shape
            m = torch.empty((b, l, 1), device=x.device).bernoulli_(0.5)
            x = x * m
        x = x.transpose(1, 2)
        x = self.repr_dropout(self.feature_extractor(x))
        return x.transpose(1, 2)


def _instance_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    b = z1.size(0)
    if b == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=0).transpose(0, 1)
    sim = torch.matmul(z, z.transpose(1, 2))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    idx = torch.arange(b, device=z1.device)
    return (logits[:, idx, b + idx - 1].mean() + logits[:, b + idx, idx].mean()) / 2.0


def _temporal_contrastive_loss(z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
    t = z1.size(1)
    if t == 1:
        return z1.new_tensor(0.0)
    z = torch.cat([z1, z2], dim=1)
    sim = torch.matmul(z, z.transpose(1, 2))
    logits = torch.tril(sim, diagonal=-1)[:, :, :-1]
    logits += torch.triu(sim, diagonal=1)[:, :, 1:]
    logits = -F.log_softmax(logits, dim=-1)
    idx = torch.arange(t, device=z1.device)
    return (logits[:, idx, t + idx - 1].mean() + logits[:, t + idx, idx].mean()) / 2.0


def hierarchical_contrastive_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    alpha: float = 0.5,
    temporal_unit: int = 0,
) -> torch.Tensor:
    with torch.amp.autocast(z1.device.type, enabled=False):
        z1 = F.normalize(z1.float(), dim=-1) * 4.0
        z2 = F.normalize(z2.float(), dim=-1) * 4.0
        loss = z1.new_tensor(0.0)
        d = 0
        while z1.size(1) > 1:
            if alpha != 0.0:
                loss = loss + alpha * _instance_contrastive_loss(z1, z2)
            if d >= temporal_unit and (1.0 - alpha) != 0.0:
                loss = loss + (1.0 - alpha) * _temporal_contrastive_loss(z1, z2)
            d += 1
            z1 = F.max_pool1d(z1.transpose(1, 2), kernel_size=2).transpose(1, 2)
            z2 = F.max_pool1d(z2.transpose(1, 2), kernel_size=2).transpose(1, 2)
        if z1.size(1) == 1:
            if alpha != 0.0:
                loss = loss + alpha * _instance_contrastive_loss(z1, z2)
            d += 1
        return loss / max(1, d)


class TS2VecAdapter(SSLAdapter):
    """TS2Vec multivariate contrastive baseline (official output_dims=320 + Ridge readout)."""

    name = "ts2vec"
    forecast_mode = "multivariate"

    def __init__(
        self,
        num_channels: int,
        context_len: int = 336,
        config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(num_channels=num_channels, context_len=context_len, config=config, seed=seed)
        output_dims = int(self.config.get("output_dims", 320))
        hidden_dims = int(self.config.get("hidden_dims", 64))
        depth = int(self.config.get("depth", 10))
        # Official TS2Vec (AAAI 2022) does NOT apply per-window RevIN (dataset-level z-score only).
        self.use_revin = bool(self.config.get("use_revin", False))
        torch.manual_seed(self.seed)
        self.model = TS2VecEncoder(
            input_dims=num_channels,
            output_dims=output_dims,
            hidden_dims=hidden_dims,
            depth=depth,
        )
        self.rng = np.random.default_rng(self.seed)

    def _maybe_norm(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.use_revin:
            return revin_normalize(x)
        zeros = torch.zeros((x.size(0), 1, x.size(2)), device=x.device, dtype=x.dtype)
        ones = torch.ones((x.size(0), 1, x.size(2)), device=x.device, dtype=x.dtype)
        return x, (zeros, ones)

    def pretrain_step(self, x: torch.Tensor, step: int, total_steps: int) -> torch.Tensor:
        x_norm, _ = self._maybe_norm(x)
        ts_l = x_norm.size(1)
        min_crop = max(16, ts_l // 4)
        crop_l = int(self.rng.integers(min_crop, ts_l + 1))
        crop_left = int(self.rng.integers(0, ts_l - crop_l + 1))
        crop_right = crop_left + crop_l
        crop_eleft = int(self.rng.integers(0, crop_left + 1))
        crop_eright = int(self.rng.integers(crop_right, ts_l + 1))

        view1 = x_norm[:, crop_eleft:crop_right, :]
        view2 = x_norm[:, crop_left:crop_eright, :]

        out1 = self.model(view1, mask=True)[:, -crop_l:, :]
        out2 = self.model(view2, mask=True)[:, :crop_l, :]
        return hierarchical_contrastive_loss(out1, out2)

    def encode_for_forecast(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x_norm, stats = self._maybe_norm(x)
        seq = self.model(x_norm, mask=False)  # [B, L, D]
        # Official TS2Vec forecasting uses last-step representation (+ mean summary)
        feat = torch.cat((seq[:, -1, :], seq.mean(dim=1)), dim=-1)
        return feat, stats

    def encode_for_classification(self, x: torch.Tensor) -> torch.Tensor:
        x_norm, _ = self._maybe_norm(x)
        seq = self.model(x_norm, mask=False)
        return torch.cat((seq[:, -1, :], seq.mean(dim=1)), dim=-1).float()

    @torch.no_grad()
    def encode(
        self,
        x: torch.Tensor,
        visible_idx: Optional[List[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        self.model.eval()
        x = x.to(self.device)
        x_norm, stats = self._maybe_norm(x)
        x_in = apply_channel_mask(x_norm, visible_idx)
        seq = self.model(x_in, mask=False)
        global_repr = torch.cat((seq[:, -1, :], seq.mean(dim=1)), dim=-1).float()
        return {
            "global_repr": global_repr,
            "channel_repr": global_repr,
            "norm_stats": tuple(s.float() for s in stats),
        }

    @torch.no_grad()
    def latent_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Official TS2Vec masked-vs-unmasked contextual representation L1 discrepancy [B, L, C]."""
        self.model.eval()
        x = x.to(self.device)
        x_in, _ = self._maybe_norm(x)
        b, l, c = x_in.shape
        r_unmasked = self.model(x_in, mask=False).float()  # [B, L, D]
        positions = torch.arange(l, device=x.device)
        n_blocks = min(4, max(2, l))
        err_t = torch.zeros((b, l), device=x.device, dtype=torch.float32)
        for block in positions.tensor_split(n_blocks):
            if block.numel() == 0:
                continue
            bmask = torch.zeros((b, l), device=x.device, dtype=torch.bool)
            bmask[:, block] = True
            r_masked = self.model(x_in, mask=False, block_mask=bmask).float()
            err_t[:, block] = (r_unmasked[:, block, :] - r_masked[:, block, :]).abs().mean(dim=-1)
        err_full = err_t.unsqueeze(-1).expand(b, l, c)
        return torch.nan_to_num(err_full, nan=0.0, posinf=1e4, neginf=0.0)
