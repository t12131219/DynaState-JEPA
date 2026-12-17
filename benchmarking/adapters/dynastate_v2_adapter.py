"""Adapter for DynaState-JEPA v2.0 (100% fair encoder-only readouts, zero raw shortcuts)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch

from dynastate_jepa.models.dynastate_v2 import DynaStateJEPAv2

from .base import SSLAdapter, subsample_channels


def _cosine_anneal(start: float, end: float, progress: float) -> float:
    return end + (start - end) * (1.0 + math.cos(math.pi * progress)) / 2.0


class DynaStateV2Adapter(SSLAdapter):
    """DynaState-JEPA v2.0 Unified Tri-Subspace Adapter."""

    name = "dynastate_v2"
    forecast_mode = "per_channel"

    def __init__(
        self,
        num_channels: int,
        context_len: int = 336,
        config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        super().__init__(num_channels=num_channels, context_len=context_len, config=config, seed=seed)
        default_patch = 12 if context_len % 12 == 0 else 4
        self.max_train_channels = int(self.config.get("max_train_channels", 48))
        self.ema_start = float(self.config.get("ema_start", 0.992))
        self.ema_end = float(self.config.get("ema_end", 0.999))
        torch.manual_seed(self.seed)
        self.model = DynaStateJEPAv2(
            seq_len=int(context_len),
            patch_len=int(self.config.get("patch_len", default_patch)),
            d_model=int(self.config.get("d_model", 128)),
            d_slow=int(self.config.get("d_slow", 48)),
            d_fast=int(self.config.get("d_fast", 80)),
            d_pred=int(self.config.get("d_pred", 64)),
            d_micro=int(self.config.get("d_micro", 64)),
            n_heads=int(self.config.get("n_heads", 4)),
            n_layers=int(self.config.get("n_layers", 3)),
            top_k=int(self.config.get("top_k", 4)),
            lag_window=int(self.config.get("lag_window", 2)),
            n_slots=int(self.config.get("n_slots", 4)),
            sig_weight=float(self.config.get("sig_weight", 0.05)),
            sig_slices=int(self.config.get("sig_slices", 128)),
        )
        self.base_sig = float(self.model.sig_weight)
        self._last_ema = self.ema_start

    def backbone_parameters(self):
        # Selective fine-tuning: unfreeze ONLY the forecasting-active path (prevents ETT overfitting!)
        params = []
        for mod in (
            self.model.stem,
            self.model.stage1,
            self.model.freq_residual,
            self.model.trend_residual,
            self.model.spec_norm,
            self.model.lag_graph,
            self.model.enc_norm,
        ):
            params.extend(p for p in mod.parameters() if p.requires_grad)
        return params

    def pretrain_step(self, x: torch.Tensor, step: int, total_steps: int) -> torch.Tensor:
        if self.max_train_channels > 0:
            x = subsample_channels(x, self.max_train_channels)
        fraction = step / max(1, total_steps - 1)
        warmup = max(1, total_steps // 5)
        eff_sig = self.base_sig * min(1.0, (step + 1) / warmup)
        tau = _cosine_anneal(1.0, 0.35, fraction)
        self._last_ema = _cosine_anneal(self.ema_start, self.ema_end, fraction)
        losses = self.model.forward_pretrain(x, tau_s=tau, sig_weight=eff_sig)
        return losses["loss"]

    def on_step_end(self, step: int, total_steps: int) -> None:
        self.model.update_ema(self._last_ema)

    def encode_for_forecast(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # 100% fair encoder-only Flatten-Patch readout: [B, C, P * d_model] (exact 3584 dims, same as ShuffleMTM!)
        rep = self.model.encode(x, visible=None, tau_s=0.5, graphs=False, loo_mask=False)
        return rep["h_L2"].flatten(2), rep["norm_stats"]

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
        rep = self.model.encode(x, visible=visible, tau_s=0.5, graphs=False, loo_mask=(visible_idx is not None))
        return {
            "global_repr": rep["global_repr"].float(),
            "channel_repr": rep["h_L2"].flatten(2).float(),
            "norm_stats": tuple(s.float() for s in rep["norm_stats"]),
        }
