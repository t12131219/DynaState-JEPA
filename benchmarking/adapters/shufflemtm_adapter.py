"""Self-contained ShuffleMTM (ICLR 2025) adapter with Flatten-Patch & differentiable fine-tuning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .base import SSLAdapter, chunked_channel_apply, resolve_patch_len, revin_normalize, subsample_channels


class CrossAttentionDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, query: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.cross_attn(query, kv, kv, need_weights=False)
        x = self.norm1(query + attn_out)
        return self.norm2(x + self.ffn(x))


class ShuffleMTMModel(nn.Module):
    def __init__(
        self,
        seq_len: int = 336,
        patch_len: int = 12,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 3,
        d_layers: int = 1,
        d_ff: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.num_patches = seq_len // patch_len
        self.d_model = d_model

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers)
        self.enc_norm = nn.LayerNorm(d_model)

        self.decoder_layers = nn.ModuleList(
            [CrossAttentionDecoderLayer(d_model, n_heads, d_ff, dropout=dropout) for _ in range(d_layers)]
        )
        self.recon_head = nn.Linear(d_model, patch_len)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, : self.num_patches * self.patch_len].reshape(x.size(0), self.num_patches, self.patch_len)

    def encode_patches(self, patches: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        tok = self.patch_embed(patches)
        if mask is not None:
            tok = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(tok), tok)
        tok = tok + self.pos_embed
        return self.enc_norm(self.encoder(tok))

    def decode(self, query: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        x = query
        for layer in self.decoder_layers:
            x = layer(x, kv)
        return self.recon_head(x)


class ShuffleMTMAdapter(SSLAdapter):
    """ShuffleMTM masked & shuffled time-series modeling baseline (Flatten-Patch head aligned)."""

    name = "shufflemtm"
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
        torch.manual_seed(self.seed)
        self.model = ShuffleMTMModel(
            seq_len=context_len,
            patch_len=resolve_patch_len(self.config, context_len),
            d_model=int(self.config.get("d_model", 128)),
            n_heads=int(self.config.get("n_heads", 4)),
            e_layers=int(self.config.get("e_layers", 3)),
            d_layers=int(self.config.get("d_layers", 1)),
            d_ff=int(self.config.get("d_ff", 256)),
        )

    def backbone_parameters(self):
        params = list(self.model.patch_embed.parameters())
        params.append(self.model.pos_embed)
        params.extend(self.model.encoder.parameters())
        params.extend(self.model.enc_norm.parameters())
        return [p for p in params if p.requires_grad]

    def pretrain_step(self, x: torch.Tensor, step: int, total_steps: int) -> torch.Tensor:
        x_norm, _ = revin_normalize(x)
        x_sub = subsample_channels(x_norm, self.max_train_channels)
        b, l, c = x_sub.shape
        x_flat = x_sub.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)
        n, p, _ = patches.shape

        mask = torch.rand((n, p), device=x.device) < self.mask_ratio
        perm = torch.argsort(torch.rand((n, p), device=x.device), dim=1)
        patches_perm = torch.gather(patches, 1, perm.unsqueeze(-1).expand_as(patches))
        mask_perm = torch.rand((n, p), device=x.device) < self.mask_ratio

        z = self.model.encode_patches(patches, mask=mask)
        z_perm = self.model.encode_patches(patches_perm, mask=mask_perm)

        pred_orig = self.model.decode(z, z_perm)
        pred_perm = self.model.decode(z_perm, z)

        loss_orig = F.mse_loss(pred_orig[mask], patches[mask]) if mask.any() else F.mse_loss(pred_orig, patches)
        loss_perm = (
            F.mse_loss(pred_perm[mask_perm], patches_perm[mask_perm])
            if mask_perm.any()
            else F.mse_loss(pred_perm, patches_perm)
        )
        return 0.5 * (loss_orig + loss_perm)

    def _encode_chunk_flat(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_flat = x_chunk.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)
        z = self.model.encode_patches(patches, mask=None)  # [B*c, P, D]
        return z.flatten(1).reshape(b, c, -1)  # [B, c, P * D]

    def _encode_chunk_pooled(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_flat = x_chunk.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)
        z = self.model.encode_patches(patches, mask=None)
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
    def _native_anomaly_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_flat = x_chunk.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)  # [N, P, patch_len]
        n, p, pl = patches.shape
        positions = torch.arange(p, device=x_chunk.device)
        n_blocks = min(4, max(2, p))
        err_patches = torch.zeros((n, p, pl), device=x_chunk.device, dtype=torch.float32)
        for block in positions.tensor_split(n_blocks):
            if block.numel() == 0:
                continue
            mask = torch.zeros((n, p), device=x_chunk.device, dtype=torch.bool)
            mask[:, block] = True
            z = self.model.encode_patches(patches, mask=mask)
            pred = self.model.decode(z, z).float()
            err_patches[:, block, :] = (pred[:, block, :] - patches[:, block, :].float()).square()
        return err_patches.reshape(b, c, p * pl)

    @torch.no_grad()
    def latent_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Native 4-block masked-reconstruction SSL anomaly score [B, L, C] (zero downstream head)."""
        self.model.eval()
        x = x.to(self.device)
        x_norm, _ = revin_normalize(x)
        err_ch = chunked_channel_apply(x_norm, self._native_anomaly_chunk, chunk_size=self.chunk_size)  # [B, C, P*pl]
        err_full = err_ch.transpose(1, 2)
        if err_full.size(1) < x.size(1):
            err_full = F.pad(err_full, (0, 0, 0, x.size(1) - err_full.size(1)), mode="replicate")
        return torch.nan_to_num(err_full[:, : x.size(1), :], nan=0.0, posinf=1e4, neginf=0.0)
