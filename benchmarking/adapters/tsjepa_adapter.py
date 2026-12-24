"""Self-contained TS-JEPA (NeurIPS 2024 WS) naive univariate JEPA baseline with Flatten-Patch support."""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .base import SSLAdapter, chunked_channel_apply, resolve_patch_len, revin_normalize, subsample_channels


def _sincos_pos_embed(num_patches: int, embed_dim: int) -> torch.Tensor:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64) / (embed_dim / 2.0)
    omega = 1.0 / (10000.0 ** omega)
    pos = np.arange(num_patches, dtype=np.float64)
    out = np.einsum("m,d->md", pos, omega)
    emb = np.concatenate([np.sin(out), np.cos(out)], axis=1)
    return torch.from_numpy(emb).float().unsqueeze(0)


class TSJEPAEncoder(nn.Module):
    def __init__(
        self,
        num_patches: int,
        patch_len: int,
        embed_dim: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.tokenizer = nn.Sequential(
            nn.Linear(patch_len, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.register_buffer("pos_embed", _sincos_pos_embed(num_patches, embed_dim), persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.encoder_norm = nn.LayerNorm(embed_dim)

    def forward(self, patches: torch.Tensor, keep_idx: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.tokenizer(patches) + self.pos_embed[:, : patches.size(1), :]
        if keep_idx is not None:
            x = torch.gather(x, 1, keep_idx.unsqueeze(-1).expand(-1, -1, self.embed_dim))
        return self.encoder_norm(self.blocks(x))


class TSJEPAPredictor(nn.Module):
    def __init__(
        self,
        num_patches: int,
        encoder_embed_dim: int = 128,
        predictor_embed_dim: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.predictor_embed = nn.Linear(encoder_embed_dim, predictor_embed_dim)
        self.register_buffer("pos_embed", _sincos_pos_embed(num_patches, predictor_embed_dim), persistent=False)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=predictor_embed_dim,
            nhead=nhead,
            dim_feedforward=int(predictor_embed_dim * mlp_ratio),
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.predictor_norm = nn.LayerNorm(predictor_embed_dim)
        self.predictor_proj = nn.Linear(predictor_embed_dim, encoder_embed_dim)

    def forward(
        self,
        encoded_ctx: torch.Tensor,
        ctx_idx: torch.Tensor,
        tgt_idx: torch.Tensor,
    ) -> torch.Tensor:
        n, ctx_len, _ = encoded_ctx.shape
        d = self.predictor_embed.out_features
        pos = self.pos_embed.expand(n, -1, -1)
        ctx_pos = torch.gather(pos, 1, ctx_idx.unsqueeze(-1).expand(-1, -1, d))
        tgt_pos = torch.gather(pos, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, d))

        x_ctx = self.predictor_embed(encoded_ctx) + ctx_pos
        x_tgt = self.mask_token.expand(n, tgt_idx.size(1), -1) + tgt_pos
        x = torch.cat([x_ctx, x_tgt], dim=1)
        x = self.predictor_norm(self.blocks(x))
        return self.predictor_proj(x[:, ctx_len:, :])


class TSJEPAModel(nn.Module):
    def __init__(
        self,
        seq_len: int = 336,
        patch_len: int = 12,
        embed_dim: int = 128,
        pred_dim: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        pred_layers: int = 2,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.num_patches = seq_len // patch_len
        self.context_encoder = TSJEPAEncoder(
            num_patches=self.num_patches,
            patch_len=patch_len,
            embed_dim=embed_dim,
            nhead=nhead,
            num_layers=num_layers,
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = TSJEPAPredictor(
            num_patches=self.num_patches,
            encoder_embed_dim=embed_dim,
            predictor_embed_dim=pred_dim,
            nhead=nhead,
            num_layers=pred_layers,
        )

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, : self.num_patches * self.patch_len].reshape(x.size(0), self.num_patches, self.patch_len)

    @torch.no_grad()
    def update_ema(self, momentum: float) -> None:
        for p_ema, p in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            p_ema.data.mul_(momentum).add_(p.data, alpha=1.0 - momentum)


class TSJEPAAdapter(SSLAdapter):
    """TS-JEPA naive univariate (channel-independent) JEPA baseline."""

    name = "tsjepa"
    forecast_mode = "per_channel"

    def __init__(
        self,
        num_channels: int,
        context_len: int = 336,
        config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(num_channels=num_channels, context_len=context_len, config=config, seed=seed)
        self.max_train_channels = int(self.config.get("max_train_channels", 64))
        self.chunk_size = int(self.config.get("chunk_size", 64))
        self.mask_ratio = float(self.config.get("mask_ratio", 0.4))
        self._last_ema = 0.996
        torch.manual_seed(self.seed)
        self.model = TSJEPAModel(
            seq_len=context_len,
            patch_len=resolve_patch_len(self.config, context_len),
            embed_dim=int(self.config.get("d_model", 128)),
            pred_dim=int(self.config.get("d_pred", 64)),
            nhead=int(self.config.get("n_heads", 4)),
            num_layers=int(self.config.get("e_layers", 3)),
            pred_layers=int(self.config.get("pred_layers", 2)),
        )

    def backbone_parameters(self):
        return [p for p in self.model.context_encoder.parameters() if p.requires_grad]

    def pretrain_step(self, x: torch.Tensor, step: int, total_steps: int) -> torch.Tensor:
        fraction = step / max(1, total_steps - 1)
        self._last_ema = 0.9999 + (0.996 - 0.9999) * (1.0 + math.cos(math.pi * fraction)) / 2.0

        x_norm, _ = revin_normalize(x)
        x_sub = subsample_channels(x_norm, self.max_train_channels)
        b, l, c = x_sub.shape
        x_flat = x_sub.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)
        n, p, _ = patches.shape

        num_tgt = max(1, min(p - 1, int(round(p * self.mask_ratio))))
        starts = torch.randint(0, p - num_tgt + 1, (n, 1), device=x.device)
        tgt_idx = starts + torch.arange(num_tgt, device=x.device).unsqueeze(0)
        mask_bool = torch.zeros((n, p), device=x.device, dtype=torch.bool)
        mask_bool.scatter_(1, tgt_idx, True)
        all_idx = torch.arange(p, device=x.device).unsqueeze(0).expand(n, -1)
        ctx_idx = all_idx[~mask_bool].reshape(n, p - num_tgt)

        ctx_latent = self.model.context_encoder(patches, keep_idx=ctx_idx)
        pred_latent = self.model.predictor(ctx_latent, ctx_idx=ctx_idx, tgt_idx=tgt_idx)

        with torch.no_grad():
            full_target = self.model.target_encoder(patches, keep_idx=None)
            full_target = F.layer_norm(full_target, (full_target.size(-1),))
            tgt_latent = torch.gather(
                full_target, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, full_target.size(-1))
            )

        return F.smooth_l1_loss(pred_latent, tgt_latent)

    def on_step_end(self, step: int, total_steps: int) -> None:
        self.model.update_ema(self._last_ema)

    def _encode_chunk_flat(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_flat = x_chunk.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)
        z = self.model.context_encoder(patches, keep_idx=None)  # [B*c, P, D]
        return z.flatten(1).reshape(b, c, -1)

    def _encode_chunk_pooled(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_flat = x_chunk.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)
        z = self.model.context_encoder(patches, keep_idx=None)
        return torch.cat((z[:, -1, :], z.mean(dim=1)), dim=-1).reshape(b, c, -1)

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
    def _latent_anomaly_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_flat = x_chunk.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)  # [N, P, patch_len]
        n, p, _ = patches.shape
        full_target = self.model.target_encoder(patches, keep_idx=None)
        full_target = F.layer_norm(full_target.float(), (full_target.size(-1),))
        positions = torch.arange(p, device=x_chunk.device)
        n_blocks = min(4, max(2, p))
        err_patch = torch.zeros((n, p), device=x_chunk.device, dtype=torch.float32)
        for block in positions.tensor_split(n_blocks):
            if block.numel() == 0 or block.numel() >= p:
                continue
            tgt_idx = block.unsqueeze(0).expand(n, -1)
            keep_mask = torch.ones(p, device=x_chunk.device, dtype=torch.bool)
            keep_mask[block] = False
            ctx_idx = positions[keep_mask].unsqueeze(0).expand(n, -1)
            ctx_latent = self.model.context_encoder(patches, keep_idx=ctx_idx)
            pred_latent = self.model.predictor(ctx_latent, ctx_idx=ctx_idx, tgt_idx=tgt_idx).float()
            tgt_latent = full_target[:, block, :]
            err_patch[:, block] = (pred_latent - tgt_latent).square().mean(dim=-1)
        err_ch = err_patch.reshape(b, c, p)
        return err_ch

    @torch.no_grad()
    def latent_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Symmetric 4-block contiguous temporal pure-JEPA prediction surprise [B, L, C]."""
        self.model.eval()
        x = x.to(self.device)
        x_norm, _ = revin_normalize(x)
        err_patch = chunked_channel_apply(x_norm, self._latent_anomaly_chunk, chunk_size=self.chunk_size)  # [B, C, P]
        err_full = err_patch.transpose(1, 2).repeat_interleave(self.model.patch_len, dim=1)
        if err_full.size(1) < x.size(1):
            err_full = F.pad(err_full, (0, 0, 0, x.size(1) - err_full.size(1)), mode="replicate")
        return torch.nan_to_num(err_full[:, : x.size(1), :], nan=0.0, posinf=1e4, neginf=0.0)


class TSJEPARandomAdapter(TSJEPAAdapter):
    """Same-backbone Random Init (w/o JEPA pretraining) control for TS-JEPA (2x2 diagnostic)."""

    name = "tsjepa_random"

    def __init__(self, num_channels: int, context_len: int = 336, config=None, seed: int = 42) -> None:
        cfg = dict(config or {})
        cfg["random_init"] = True
        super().__init__(num_channels=num_channels, context_len=context_len, config=cfg, seed=seed)
