"""Self-contained TF-C (NeurIPS 2022) adapter with Flatten-Patch & differentiable fine-tuning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .base import SSLAdapter, chunked_channel_apply, resolve_patch_len, revin_normalize, subsample_channels


def _nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    with torch.amp.autocast(z1.device.type, enabled=False):
        z1 = F.normalize(z1.float(), dim=-1)
        z2 = F.normalize(z2.float(), dim=-1)
        n = z1.size(0)
        if n < 2:
            return z1.new_tensor(0.0)
        z = torch.cat([z1, z2], dim=0)
        sim = torch.matmul(z, z.T) / temperature
        mask = torch.eye(2 * n, device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(mask, -1e9)
        targets = torch.cat([torch.arange(n, 2 * n, device=z.device), torch.arange(0, n, device=z.device)])
        return F.cross_entropy(sim, targets)


def _time_augment(x: torch.Tensor) -> torch.Tensor:
    scale = 1.0 + 0.1 * torch.randn((x.size(0), 1), device=x.device, dtype=x.dtype)
    noise = 0.05 * torch.randn_like(x)
    return x * scale + noise


def _freq_augment(x_f: torch.Tensor) -> torch.Tensor:
    drop = torch.empty_like(x_f).bernoulli_(0.9)
    noise = 0.05 * torch.randn_like(x_f) * x_f.std(dim=-1, keepdim=True).clamp_min(1e-3)
    return (x_f * drop + noise).clamp_min(0.0)


class TFCEncoder(nn.Module):
    def __init__(
        self,
        seq_len: int = 336,
        patch_len: int = 12,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.freq_len = seq_len // 2 + 1
        self.n_t_patches = max(1, seq_len // patch_len)
        self.n_f_patches = max(1, (self.freq_len + patch_len - 1) // patch_len)

        self.t_embed = nn.Linear(patch_len, d_model)
        self.t_pos = nn.Parameter(torch.zeros(1, self.n_t_patches, d_model))
        t_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            dropout=0.1, activation="gelu", batch_first=True,
        )
        self.transformer_encoder_t = nn.TransformerEncoder(t_layer, num_layers=n_layers)
        self.projector_t = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, d_model),
        )

        self.f_embed = nn.Linear(patch_len, d_model)
        self.f_pos = nn.Parameter(torch.zeros(1, self.n_f_patches, d_model))
        f_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model,
            dropout=0.1, activation="gelu", batch_first=True,
        )
        self.transformer_encoder_f = nn.TransformerEncoder(f_layer, num_layers=n_layers)
        self.projector_f = nn.Sequential(
            nn.Linear(d_model, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, d_model),
        )
        nn.init.normal_(self.t_pos, std=0.02)
        nn.init.normal_(self.f_pos, std=0.02)

    def _patchify(self, x: torch.Tensor, n_patches: int) -> torch.Tensor:
        target_len = n_patches * self.patch_len
        if x.size(-1) < target_len:
            x = F.pad(x, (0, target_len - x.size(-1)))
        else:
            x = x[..., :target_len]
        return x.reshape(x.size(0), n_patches, self.patch_len)

    def forward_seq(self, x_t: torch.Tensor, x_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pt = self._patchify(x_t, self.n_t_patches)
        ht_seq = self.transformer_encoder_t(self.t_embed(pt) + self.t_pos)  # [N, P_t, D]
        pf = self._patchify(x_f, self.n_f_patches)
        hf_seq = self.transformer_encoder_f(self.f_embed(pf) + self.f_pos)  # [N, P_f, D]
        return ht_seq, hf_seq

    def forward(self, x_t: torch.Tensor, x_f: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ht_seq, hf_seq = self.forward_seq(x_t, x_f)
        h_time = ht_seq.mean(dim=1)
        z_time = self.projector_t(h_time)
        h_freq = hf_seq.mean(dim=1)
        z_freq = self.projector_f(h_freq)
        return h_time, z_time, h_freq, z_freq


class TFCAdapter(SSLAdapter):
    """TF-C time-frequency contrastive baseline (channel-independent)."""

    name = "tfc"
    forecast_mode = "per_channel"

    def __init__(
        self,
        num_channels: int,
        context_len: int = 336,
        config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(num_channels=num_channels, context_len=context_len, config=config, seed=seed)
        self.d_model = int(self.config.get("d_model", 128))
        self.max_train_channels = int(self.config.get("max_train_channels", 64))
        self.chunk_size = int(self.config.get("chunk_size", 64))
        self.lambda_tf = float(self.config.get("lambda_tf", 0.2))
        self.temperature = float(self.config.get("temperature", 0.2))
        torch.manual_seed(self.seed)
        self.model = TFCEncoder(
            seq_len=context_len,
            patch_len=resolve_patch_len(self.config, context_len),
            d_model=self.d_model,
            n_heads=int(self.config.get("n_heads", 4)),
            n_layers=int(self.config.get("n_layers", 2)),
        )

    @staticmethod
    def _to_freq(x_t: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfft(x_t.float(), dim=-1).abs().to(x_t.dtype)

    def pretrain_step(self, x: torch.Tensor, step: int, total_steps: int) -> torch.Tensor:
        x_norm, _ = revin_normalize(x)
        x_sub = subsample_channels(x_norm, self.max_train_channels)
        b, l, c = x_sub.shape
        x_t = x_sub.transpose(1, 2).reshape(b * c, l)
        max_n = int(self.config.get("max_contrast_batch", 256))
        if x_t.size(0) > max_n:
            idx = torch.randperm(x_t.size(0), device=x_t.device)[:max_n]
            x_t = x_t.index_select(0, idx)
        x_f = self._to_freq(x_t)
        x_t_aug = _time_augment(x_t)
        x_f_aug = _freq_augment(x_f)

        h_t, z_t, h_f, z_f = self.model(x_t, x_f)
        h_t_aug, z_t_aug, h_f_aug, z_f_aug = self.model(x_t_aug, x_f_aug)

        loss_t = _nt_xent_loss(h_t, h_t_aug, self.temperature)
        loss_f = _nt_xent_loss(h_f, h_f_aug, self.temperature)
        loss_tf = (
            _nt_xent_loss(z_t, z_f, self.temperature)
            + _nt_xent_loss(z_t, z_f_aug, self.temperature)
            + _nt_xent_loss(z_t_aug, z_f, self.temperature)
        ) / 3.0
        return loss_t + loss_f + self.lambda_tf * loss_tf

    def _encode_chunk_flat(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_t = x_chunk.transpose(1, 2).reshape(b * c, l)
        x_f = self._to_freq(x_t)
        ht_seq, hf_seq = self.model.forward_seq(x_t, x_f)
        # Preserve full temporal phase (flattened time patches) + spectral summary
        feat = torch.cat((ht_seq.flatten(1), hf_seq.mean(dim=1)), dim=-1)
        return feat.reshape(b, c, -1)

    def _encode_chunk_pooled(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_t = x_chunk.transpose(1, 2).reshape(b * c, l)
        x_f = self._to_freq(x_t)
        h_t, _, h_f, _ = self.model(x_t, x_f)
        return torch.cat((h_t, h_f), dim=-1).reshape(b, c, -1)

    def encode_for_forecast(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        x_norm, stats = revin_normalize(x)
        chan_repr = chunked_channel_apply(x_norm, self._encode_chunk_flat, chunk_size=self.chunk_size)
        return chan_repr, stats

    def encode_for_classification(self, x: torch.Tensor) -> torch.Tensor:
        x_norm, _ = revin_normalize(x)
        chan_pooled = chunked_channel_apply(x_norm, self._encode_chunk_pooled, chunk_size=self.chunk_size)
        return chan_pooled.mean(dim=1).float()

    @torch.no_grad()
    def encode(
        self,
        x: torch.Tensor,
        visible_idx: Optional[List[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        self.model.eval()
        x = x.to(self.device)
        x_norm, stats = revin_normalize(x)
        if visible_idx is not None:
            x_vis = x_norm[..., visible_idx]
            vis_repr = chunked_channel_apply(x_vis, self._encode_chunk_pooled, chunk_size=self.chunk_size)
            return {
                "global_repr": vis_repr.mean(dim=1).float(),
                "channel_repr": vis_repr.float(),
                "norm_stats": tuple(s.float() for s in stats),
            }
        chan_pooled = chunked_channel_apply(x_norm, self._encode_chunk_pooled, chunk_size=self.chunk_size)
        chan_flat = chunked_channel_apply(x_norm, self._encode_chunk_flat, chunk_size=self.chunk_size)
        return {
            "global_repr": chan_pooled.mean(dim=1).float(),
            "channel_repr": chan_flat.float(),
            "norm_stats": tuple(s.float() for s in stats),
        }

    @torch.no_grad()
    def _tf_anomaly_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_t = x_chunk.transpose(1, 2).reshape(b * c, l)
        x_f = self._to_freq(x_t)
        _, z_t, _, z_f = self.model(x_t, x_f)
        z_t = F.normalize(z_t.float(), dim=-1)
        z_f = F.normalize(z_f.float(), dim=-1)
        # Native TF-C time-frequency consistency violation per channel
        mismatch = (z_t - z_f).square().mean(dim=-1).reshape(b, c, 1).expand(b, c, l)
        return mismatch

    @torch.no_grad()
    def latent_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Native TF-C time-frequency consistency divergence [B, L, C]."""
        self.model.eval()
        x = x.to(self.device)
        x_norm, _ = revin_normalize(x)
        err = chunked_channel_apply(x_norm, self._tf_anomaly_chunk, chunk_size=self.chunk_size).transpose(1, 2)
        return torch.nan_to_num(err, nan=0.0, posinf=1e4, neginf=0.0)
