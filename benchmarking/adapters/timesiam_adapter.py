"""TimeSiam (ICML 2024) adapter: Siamese past-to-current subseries masked pretraining.

Faithfully implements Chen/Dong et al. (ICML 2024, "TimeSiam: A Pre-Training Framework
for Siamese Time-Series Modeling"):
  - Shared Siamese PatchTST-style Transformer encoder operating on RevIN-normalized channels.
  - Past-to-current subseries pairing with temporal lineage distance ``d`` encoded via
    learnable Lineage Embeddings.
  - Cross-attention decoder predicting masked current patches from lineage-conditioned past
    representations in normalized patch space.
  - Parameter-matched (~1.75M params) with unified adaptive patching and channel subsampling.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .base import (
    SSLAdapter,
    apply_channel_mask,
    chunked_channel_apply,
    resolve_patch_len,
    revin_normalize,
    subsample_channels,
)


class _CrossAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(query)
        k = self.norm_kv(kv)
        out, _ = self.attn(q, k, k, need_weights=False)
        x = query + out
        return x + self.ff(self.norm_ff(x))


class TimeSiamModel(nn.Module):
    """Siamese Transformer encoder + Lineage Embeddings + Cross-Attention decoder."""

    def __init__(
        self,
        seq_len: int = 336,
        patch_len: int = 12,
        d_model: int = 192,
        n_heads: int = 4,
        e_layers: int = 3,
        d_layers: int = 1,
        d_ff: int = 384,
        num_lineages: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.num_patches = seq_len // patch_len
        self.d_model = d_model
        self.num_lineages = num_lineages

        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, d_model) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.lineage_embed = nn.Embedding(num_lineages, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers)
        self.enc_norm = nn.LayerNorm(d_model)
        self.decoder_layers = nn.ModuleList(
            [_CrossAttnBlock(d_model, n_heads, d_ff, dropout=dropout) for _ in range(d_layers)]
        )
        self.recon_head = nn.Linear(d_model, patch_len)

    def patchify(self, x_flat: torch.Tensor) -> torch.Tensor:
        return x_flat[:, : self.num_patches * self.patch_len].reshape(
            x_flat.size(0), self.num_patches, self.patch_len
        )

    def encode_patches(
        self,
        patches: torch.Tensor,
        *,
        mask: Optional[torch.Tensor] = None,
        pos_offset: int = 0,
    ) -> torch.Tensor:
        n, p, _ = patches.shape
        tok = self.patch_embed(patches)
        if mask is not None:
            tok = torch.where(mask.unsqueeze(-1), self.mask_token.expand(n, p, -1).to(tok.dtype), tok)
        pos = self.pos_embed[:, pos_offset : pos_offset + p, :]
        return self.enc_norm(self.encoder(tok + pos))

    def decode(self, curr_q: torch.Tensor, past_kv: torch.Tensor) -> torch.Tensor:
        x = curr_q
        for layer in self.decoder_layers:
            x = layer(x, past_kv)
        return self.recon_head(x)


class TimeSiamAdapter(SSLAdapter):
    """TimeSiam (ICML 2024) Siamese masked subseries pretraining baseline."""

    name = "timesiam"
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
        self.num_lineages = int(self.config.get("num_lineages", 4))
        torch.manual_seed(self.seed)
        self.model = TimeSiamModel(
            seq_len=context_len,
            patch_len=resolve_patch_len(self.config, context_len),
            d_model=int(self.config.get("d_model", 192)),
            n_heads=int(self.config.get("n_heads", 4)),
            e_layers=int(self.config.get("e_layers", 3)),
            d_layers=int(self.config.get("d_layers", 1)),
            d_ff=int(self.config.get("d_ff", 384)),
            num_lineages=self.num_lineages,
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
        patches = self.model.patchify(x_flat)  # [N, P, patch_len]
        n, p, _ = patches.shape

        # Split into past & current subseries separated by sampled temporal lineage distance d
        sub_p = max(2, p // 2)
        max_shift = max(1, p - sub_p)
        shift = int(torch.randint(1, max_shift + 1, (1,), device=x.device).item())
        curr_start = p - sub_p
        past_start = max(0, curr_start - shift)

        past_patches = patches[:, past_start : past_start + sub_p, :]
        curr_patches = patches[:, curr_start : curr_start + sub_p, :]

        # Map temporal shift into discrete lineage bucket in [0, num_lineages - 1]
        lin_idx = min(self.num_lineages - 1, int((shift - 1) * self.num_lineages // max(1, max_shift)))
        lin_emb = self.model.lineage_embed(torch.tensor(lin_idx, device=x.device)).view(1, 1, -1)

        mask_curr = torch.rand((n, sub_p), device=x.device) < self.mask_ratio
        if not mask_curr.any():
            mask_curr[:, -1] = True

        # Shared Siamese encoder for past (unmasked) and current (masked)
        z_past = self.model.encode_patches(past_patches, mask=None, pos_offset=past_start) + lin_emb
        z_curr = self.model.encode_patches(curr_patches, mask=mask_curr, pos_offset=curr_start)

        pred_curr = self.model.decode(z_curr, z_past)
        loss_siam = F.mse_loss(pred_curr[mask_curr], curr_patches[mask_curr])

        # Also regularize full-window self-prediction with lineage 0 so full-length pos_embed is trained
        mask_full = torch.rand((n, p), device=x.device) < self.mask_ratio
        if not mask_full.any():
            mask_full[:, -1] = True
        z_full = self.model.encode_patches(patches, mask=mask_full, pos_offset=0)
        lin0 = self.model.lineage_embed(torch.tensor(0, device=x.device)).view(1, 1, -1)
        pred_full = self.model.decode(z_full, z_full + lin0)
        loss_full = F.mse_loss(pred_full[mask_full], patches[mask_full])

        return 0.7 * loss_siam + 0.3 * loss_full

    def _encode_chunk_flat(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_flat = x_chunk.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)
        z = self.model.encode_patches(patches, mask=None, pos_offset=0)
        return z.flatten(1).reshape(b, c, -1)

    def _encode_chunk_pooled(self, x_chunk: torch.Tensor) -> torch.Tensor:
        b, l, c = x_chunk.shape
        x_flat = x_chunk.transpose(1, 2).reshape(b * c, l)
        patches = self.model.patchify(x_flat)
        z = self.model.encode_patches(patches, mask=None, pos_offset=0)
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
        x_masked = apply_channel_mask(x, visible_idx)
        x_norm, stats = revin_normalize(x_masked)
        chan_repr = chunked_channel_apply(x_norm, self._encode_chunk_flat, chunk_size=self.chunk_size)
        chan_pooled = chunked_channel_apply(x_norm, self._encode_chunk_pooled, chunk_size=self.chunk_size)
        if visible_idx is not None and len(visible_idx) > 0:
            global_repr = chan_pooled[:, visible_idx, :].mean(dim=1)
        else:
            global_repr = chan_pooled.mean(dim=1)
        return {
            "global_repr": global_repr.float(),
            "channel_repr": chan_repr.float(),
            "norm_stats": tuple(s.float() for s in stats),
        }

    @torch.no_grad()
    def latent_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """Native 4-block contiguous Siamese masked-reconstruction error [B, L, C]."""
        self.model.eval()
        x = x.to(self.device)
        x_norm, _ = revin_normalize(x)
        b, l, c = x_norm.shape
        p = self.model.num_patches
        pl = self.model.patch_len
        lin0 = self.model.lineage_embed(torch.tensor(0, device=x.device)).view(1, 1, -1)

        def _score_chunk(x_chunk: torch.Tensor) -> torch.Tensor:
            cb, cl, cc = x_chunk.shape
            patches = self.model.patchify(x_chunk.transpose(1, 2).reshape(cb * cc, cl))
            n = patches.size(0)
            positions = torch.arange(p, device=x.device)
            n_blocks = min(4, max(2, p))
            err_patch = torch.zeros((n, p), device=x.device, dtype=torch.float32)
            for block in positions.tensor_split(n_blocks):
                if block.numel() == 0:
                    continue
                mask = torch.zeros((n, p), device=x.device, dtype=torch.bool)
                mask[:, block] = True
                z_m = self.model.encode_patches(patches, mask=mask, pos_offset=0)
                pred = self.model.decode(z_m, z_m + lin0)
                err = (pred.float() - patches.float()).square().mean(dim=-1)
                err_patch[:, block] = err[:, block]
            return err_patch.reshape(cb, cc, p)

        err_all = chunked_channel_apply(x_norm, _score_chunk, chunk_size=self.chunk_size)
        err_full = err_all.transpose(1, 2).repeat_interleave(pl, dim=1)
        if err_full.size(1) < l:
            err_full = F.pad(err_full, (0, 0, 0, l - err_full.size(1)), mode="replicate")
        return torch.nan_to_num(err_full[:, :l, :], nan=0.0, posinf=1e4, neginf=0.0)
