"""DynaState-JEPA adapters with encoder-only readouts."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.nn import functional as F

from dynastate_jepa.models.baselines import build_model

from .base import SSLAdapter, subsample_channels


def _cosine_anneal(start: float, end: float, progress: float) -> float:
    return end + (start - end) * (1.0 + math.cos(math.pi * progress)) / 2.0


class DynaStateAdapter(SSLAdapter):
    """Adapter for DynaState-JEPA v1.3 (Competitive Multi-Slot PMA + Causal Lag Graph + SIGReg)."""

    name = "dynastate_v1_3"
    forecast_mode = "per_channel"
    default_use_freq_residual = False
    default_v15_mode = False
    default_v16_mode = False
    default_v17_mode = False
    default_v18_mode = False

    def __init__(
        self,
        num_channels: int,
        context_len: int = 336,
        config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(num_channels=num_channels, context_len=context_len, config=config, seed=seed)
        default_patch = 12 if context_len % 12 == 0 else 4
        v15 = bool(self.config.get("v15_mode", self.default_v15_mode))
        self.v15_mode = v15
        self.v18_mode = self.default_v18_mode
        if self.v18_mode and "patch_len" not in self.config and context_len <= 192:
            if context_len % 6 == 0:
                default_patch = 6
            elif context_len % 4 == 0:
                default_patch = 4
        self.v17_mode = self.default_v17_mode or self.v18_mode
        self.v16_mode = self.default_v16_mode or self.v17_mode
        modern = v15 or self.v16_mode
        self.max_train_channels = int(self.config.get("max_train_channels", 64 if modern else 0))
        self.ema_start = float(self.config.get("ema_start", 0.985 if modern else 0.996))
        self.ema_end = float(self.config.get("ema_end", 0.999 if modern else 0.9999))
        model_cfg = {
            "n_slots": int(self.config.get("n_slots", 4)),
            "seq_len": int(context_len),
            "patch_len": int(self.config.get("patch_len", default_patch)),
            "d_model": int(self.config.get("d_model", 128)),
            "d_slow": int(self.config.get("d_slow", 48)),
            "d_fast": int(self.config.get("d_fast", 80)),
            "d_pred": int(self.config.get("d_pred", 64)),
            "n_heads": int(self.config.get("n_heads", 4)),
            "top_k": int(self.config.get("top_k", 4)),
            "lag_window": int(self.config.get("lag_window", 3)),
            "causal_lag": bool(self.config.get("causal_lag", True)),
            "sig_weight": float(self.config.get("sig_weight", 0.05)),
            "sig_grad_scale": float(self.config.get("sig_grad_scale", 0.25)),
            "sig_slices": int(self.config.get("sig_slices", 128)),
            "use_freq_residual": bool(self.config.get("use_freq_residual", self.default_use_freq_residual)),
            "v15_mode": v15,
            "v16_mode": self.v16_mode,
            "v17_mode": self.v17_mode,
            "v18_mode": self.v18_mode,
        }
        torch.manual_seed(self.seed)
        self.model = build_model("dynastate_mvp", **model_cfg)
        self.base_sig = float(self.model.sig_weight)
        self._last_ema = self.ema_start

    def backbone_parameters(self):
        return [p for p in self.model.encoder.parameters() if p.requires_grad]

    def pretrain_step(self, x: torch.Tensor, step: int, total_steps: int) -> torch.Tensor:
        if self.max_train_channels > 0:
            x = subsample_channels(x, self.max_train_channels)
        fraction = step / max(1, total_steps - 1)
        warmup = max(1, total_steps // 5)
        eff_sig = self.base_sig * min(1.0, (step + 1) / warmup)
        tau = _cosine_anneal(1.0, 0.1, fraction)
        rec = 0.0 if self.v16_mode else _cosine_anneal(0.5, 0.05, fraction)
        self._last_ema = _cosine_anneal(self.ema_start, self.ema_end, fraction)
        losses, _ = self.model.forward_pretrain(
            x,
            tau_s=tau,
            rec_weight=rec,
            return_graph=False,
            sig_weight=eff_sig,
            progress=fraction,
        )
        return losses["loss"]

    def on_step_end(self, step: int, total_steps: int) -> None:
        self.model.update_ema(self._last_ema)

    def encode_for_forecast(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Strictly encoder-only Flatten-Patch + state readout (zero unfair raw_norm shortcut).
        rep = self.model.encode(x, visible=None, graphs=False)
        c = x.size(-1)
        flat_patches = rep["h_L2"].flatten(2)  # [B, C, P * d_model]
        state_ctx = rep["S_L3"][:, -1].unsqueeze(1).expand(-1, c, -1)  # [B, C, d_slow]
        features = torch.cat((flat_patches, state_ctx), dim=-1)
        return features, rep["norm_stats"]

    @torch.no_grad()
    def encode(
        self,
        x: torch.Tensor,
        visible_idx: Optional[List[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        self.model.eval()
        x = x.to(self.device)
        b, l, c = x.shape
        p = l // self.model.patch_len
        visible = None
        if visible_idx is not None:
            visible = torch.zeros((b, c, p), device=self.device, dtype=torch.bool)
            visible[:, visible_idx, :] = True

        rep = self.model.encode(x, visible=visible, graphs=False)
        if self.v15_mode:
            # v1.5 compact dual-timescale global_repr: z_slow (S_L3 + S_global) + instantaneous z_fast[-1]
            s_last = F.layer_norm(rep["S_L3"][:, -1].float(), (self.model.d_slow,))
            s_glob = F.layer_norm(rep["S_global"].float(), (self.model.d_slow,))
            if visible_idx is not None:
                z_fast_last = rep["z_fast"][:, visible_idx, -1, :].mean(dim=1).float()
            else:
                z_fast_last = rep["z_fast"][:, :, -1, :].mean(dim=1).float()
            z_fast_last = F.layer_norm(z_fast_last, (self.model.d_fast,))
            global_repr = torch.cat((s_last, s_glob, z_fast_last), dim=-1)
        else:
            slots = rep.get("S_L3_slots")
            if slots is not None and slots.size(-2) > 1:
                global_repr = torch.cat(
                    (slots[:, -1].flatten(-2), rep["S_global_slots"].flatten(-2)),
                    dim=-1,
                )
            else:
                global_repr = torch.cat((rep["S_L3"][:, -1], rep["S_global"]), dim=-1)

        flat_patches = rep["h_L2"].flatten(2)
        state_ctx = rep["S_L3"][:, -1].unsqueeze(1).expand(-1, c, -1)
        channel_repr = torch.cat((flat_patches, state_ctx), dim=-1)

        return {
            "global_repr": global_repr.float(),
            "channel_repr": channel_repr.float(),
            "norm_stats": tuple(s.float() for s in rep["norm_stats"]),
        }


class DynaStateV14Adapter(DynaStateAdapter):
    """DynaState-JEPA v1.4 (fair encoder-only readout, raw_norm shortcut removed)."""

    name = "dynastate_v1_4"
    default_use_freq_residual = True
    default_v15_mode = False


class DynaStateV15Adapter(DynaStateAdapter):
    """DynaState-JEPA v1.5: 25% proportional masking + fast spectra + AC spectral residual + perm-equivariant."""

    name = "dynastate_v1_5"
    default_use_freq_residual = True
    default_v15_mode = True


class DynaStateV16Adapter(DynaStateAdapter):
    """Pure JEPA with an encoder-only forecast readout and EMA state summaries."""

    name = "dynastate_v1_6"
    default_use_freq_residual = True
    default_v16_mode = True

    def encode_for_forecast(self, x):
        rep = self.model.encode(x, graphs=False)
        return rep["h_L2"].flatten(2), rep["norm_stats"]

    @torch.no_grad()
    def encode(self, x, visible_idx=None):
        self.model.eval()
        x = x.to(self.device)
        b, length, c = x.shape
        visible = None
        if visible_idx is not None:
            visible = torch.zeros((b, c, length // self.model.patch_len),
                                  device=x.device, dtype=torch.bool)
            visible[:, visible_idx] = True
        rep = self.model.target_encoder(x, visible=visible, graphs=False, target_mode=True)
        slots = rep["S_L3_slots"][:, -1].flatten(1).float()
        global_slots = rep["S_global_slots"].flatten(1).float()
        fast = rep["z_fast"].float()
        h1 = rep["h_L1"].float()
        stats = tuple(stat.float() for stat in rep["norm_stats"])
        mu, sd = stats
        log_sd = sd.log()
        if visible_idx is not None:
            fast, h1 = fast[:, visible_idx], h1[:, visible_idx]
            mu, log_sd = mu[..., visible_idx], log_sd[..., visible_idx]
        if fast.size(1):
            fast_summary = torch.cat((fast.mean(2), fast.std(2, unbiased=False), fast.amax(2)), -1)
            fast_summary = fast_summary.amax(1)
            h1_summary = h1.mean((1, 2))
            scale_summary = torch.cat((mu.mean(-1), mu.std(-1, unbiased=False),
                                       log_sd.mean(-1), log_sd.std(-1, unbiased=False)), -1)
        else:
            fast_summary = fast.new_zeros((b, 3 * self.model.d_fast))
            h1_summary = h1.new_zeros((b, self.model.d_model))
            scale_summary = mu.new_zeros((b, 4))
        return {
            "global_repr": torch.cat((slots, global_slots, fast_summary, h1_summary, scale_summary), -1),
            "channel_repr": rep["h_L2"].flatten(2).float(),
            "norm_stats": stats,
        }


class DynaStateV17Adapter(DynaStateV16Adapter):
    """Structured dynamics with EMA state summaries and encoder-only patch readout."""

    name = "dynastate_v1_7"
    default_v17_mode = True


class DynaStateV18Adapter(DynaStateV17Adapter):
    """Pure JEPA with a temporal pyramid and channel-invariant EMA summaries."""

    name = "dynastate_v1_8"
    default_v18_mode = True

    @staticmethod
    def _dual_axis_summary(tokens):
        if tokens.size(1) == 0:
            zeros = tokens.new_zeros((tokens.size(0), 3 * tokens.size(-1)))
            return zeros, zeros, zeros
        temporal = torch.cat((tokens.mean(2), tokens.std(2, unbiased=False), tokens.amax(2)), dim=-1)
        return temporal.mean(1), temporal.std(1, unbiased=False), temporal.amax(1)

    @torch.no_grad()
    def encode(self, x, visible_idx=None):
        self.model.eval()
        x = x.to(self.device)
        b, length, c = x.shape
        visible = None
        channels = torch.ones(c, device=x.device, dtype=torch.bool)
        if visible_idx is not None:
            channels.fill_(False)
            channels[visible_idx] = True
            visible = channels.view(1, c, 1).expand(b, c, length // self.model.patch_len)
        rep = self.model.target_encoder(x, visible=visible, graphs=False, target_mode=True)
        slots = rep["S_L3_slots"][:, -1].flatten(1).float()
        global_slots = rep["S_global_slots"].flatten(1).float()
        slow = rep["S_L3"].float()
        early, mid, late = slow.tensor_split(3, dim=1)
        if late.size(1) == 0:
            # With two patches, interpolate the middle segment between the endpoints.
            mid, late = slow.mean(1, keepdim=True), mid
        pyramid = torch.cat((early.mean(1), mid.mean(1), late.mean(1), slow[:, -1] - slow[:, 0]), -1)

        fast = rep["z_fast"][:, channels].float()
        h1 = rep["h_L1"][:, channels].float()
        stats = tuple(stat.float() for stat in rep["norm_stats"])
        mu, sd = stats
        if h1.size(1):
            h1_summary = torch.cat((h1.mean((1, 2)), h1.std((1, 2), unbiased=False)), dim=-1)
            mu, log_sd = mu[..., channels], sd[..., channels].log()
            scale_summary = torch.cat((mu.mean(-1), mu.std(-1, unbiased=False),
                                       log_sd.mean(-1), log_sd.std(-1, unbiased=False)), -1)
        else:
            h1_summary = h1.new_zeros((b, 2 * self.model.d_model))
            scale_summary = mu.new_zeros((b, 4))
        blocks = (slots, global_slots, pyramid, *self._dual_axis_summary(fast),
                  h1_summary, scale_summary)
        return {
            "global_repr": torch.cat([F.layer_norm(block, (block.size(-1),)) for block in blocks], -1),
            "channel_repr": rep["h_L2"].flatten(2).float(),
            "norm_stats": stats,
        }
