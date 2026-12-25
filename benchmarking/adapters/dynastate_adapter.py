"""DynaState-JEPA adapters with encoder-only readouts."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.nn import functional as F

from dynastate_jepa.models.baselines import build_model

from .base import SSLAdapter, adaptive_patch_len, subsample_channels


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
    default_v19_mode = False
    default_v20_mode = False
    default_v21_mode = False
    default_v22_mode = False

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
        self.v22_mode = self.default_v22_mode
        self.v21_mode = self.default_v21_mode or self.v22_mode
        self.v20_mode = self.default_v20_mode or self.v21_mode
        self.v19_mode = self.default_v19_mode
        self.v18_mode = self.default_v18_mode or self.v19_mode
        if self.v20_mode:
            if "patch_len" not in self.config or str(self.config.get("patch_len", "")).lower() == "auto":
                default_patch = adaptive_patch_len(context_len)
        elif self.v19_mode:
            if "patch_len" not in self.config and context_len <= 160:
                if context_len % 4 == 0:
                    default_patch = 4
                elif context_len % 6 == 0:
                    default_patch = 6
        elif self.v18_mode and "patch_len" not in self.config and context_len <= 192:
            if context_len % 6 == 0:
                default_patch = 6
            elif context_len % 4 == 0:
                default_patch = 4
        self.v17_mode = self.default_v17_mode or self.v18_mode
        self.v16_mode = self.default_v16_mode or self.v17_mode or self.v20_mode
        modern = v15 or self.v16_mode
        self.max_train_channels = int(self.config.get("max_train_channels", 64 if modern else 0))
        self.ema_start = float(self.config.get("ema_start", 0.985 if modern else 0.996))
        self.ema_end = float(self.config.get("ema_end", 0.999 if modern else 0.9999))
        raw_patch = self.config.get("patch_len", default_patch)
        resolved_patch = default_patch if (raw_patch is None or str(raw_patch).lower() == "auto") else int(raw_patch)
        model_cfg = {
            "n_slots": int(self.config.get("n_slots", 4)),
            "seq_len": int(context_len),
            "patch_len": resolved_patch,
            "d_model": int(self.config.get("d_model", 128)),
            "d_slow": int(self.config.get("d_slow", 48)),
            "d_fast": int(self.config.get("d_fast", 80)),
            "d_pred": int(self.config.get("d_pred", 64)),
            "n_heads": int(self.config.get("n_heads", 4)),
            "top_k": int(self.config.get("top_k", 4)),
            "lag_window": int(self.config.get("lag_window", 3)),
            "use_lag_graph": bool(self.config.get("use_lag_graph", True)),
            "use_subspace_binding": bool(self.config.get("use_subspace_binding", True)),
            "causal_lag": bool(self.config.get("causal_lag", True)),
            "sig_weight": float(self.config.get("sig_weight", 0.05)),
            "sig_grad_scale": float(self.config.get("sig_grad_scale", 0.25)),
            "sig_slices": int(self.config.get("sig_slices", 128)),
            "use_freq_residual": bool(self.config.get("use_freq_residual", self.default_use_freq_residual)),
            "v15_mode": v15,
            "v16_mode": self.v16_mode,
            "v17_mode": self.v17_mode,
            "v18_mode": self.v18_mode,
            "v19_mode": self.v19_mode,
            "v20_mode": self.v20_mode,
            "v21_mode": self.v21_mode,
            "v22_mode": self.v22_mode,
            "use_state_gate": bool(self.config.get("use_state_gate", True)),
            "use_spectral_residual": bool(self.config.get("use_spectral_residual", True)),
            "use_koopman_disp": bool(self.config.get("use_koopman_disp", True)),
            "use_local_conv": bool(self.config.get("use_local_conv", True)),
            "revin_gate_tau": self.config.get("revin_gate_tau", None),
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

    def _format_base_global_repr(self, rep: Dict[str, torch.Tensor], visible_idx: Optional[List[int]] = None) -> torch.Tensor:
        if self.v15_mode:
            s_last = F.layer_norm(rep["S_L3"][:, -1].float(), (self.model.d_slow,))
            s_glob = F.layer_norm(rep["S_global"].float(), (self.model.d_slow,))
            if visible_idx is not None:
                z_fast_last = rep["z_fast"][:, visible_idx, -1, :].mean(dim=1).float()
            else:
                z_fast_last = rep["z_fast"][:, :, -1, :].mean(dim=1).float()
            z_fast_last = F.layer_norm(z_fast_last, (self.model.d_fast,))
            return torch.cat((s_last, s_glob, z_fast_last), dim=-1)
        slots = rep.get("S_L3_slots")
        if slots is not None and slots.size(-2) > 1:
            return torch.cat(
                (slots[:, -1].flatten(-2), rep["S_global_slots"].flatten(-2)),
                dim=-1,
            )
        return torch.cat((rep["S_L3"][:, -1], rep["S_global"]), dim=-1)

    def encode_for_classification(self, x: torch.Tensor) -> torch.Tensor:
        rep = self.model.encode(x, visible=None, graphs=False)
        return self._format_base_global_repr(rep, visible_idx=None).float()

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
        global_repr = self._format_base_global_repr(rep, visible_idx=visible_idx)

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

    def _format_v16_global_repr(self, rep, visible_idx=None):
        b = rep["z_fast"].size(0)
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
        return torch.cat((slots, global_slots, fast_summary, h1_summary, scale_summary), -1), stats

    def encode_for_classification(self, x: torch.Tensor) -> torch.Tensor:
        rep = self.model.encode(x, visible=None, graphs=False)
        global_repr, _ = self._format_v16_global_repr(rep, visible_idx=None)
        return global_repr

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
        global_repr, stats = self._format_v16_global_repr(rep, visible_idx=visible_idx)
        return {
            "global_repr": global_repr,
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

    def _extra_global_blocks(self, slow, fast):
        return ()

    def _format_v18_global_repr(self, rep, channels):
        b = rep["z_fast"].size(0)
        slots = rep["S_L3_slots"][:, -1].flatten(1).float()
        global_slots = rep["S_global_slots"].flatten(1).float()
        slow = rep["S_L3"].float()
        early, mid, late = slow.tensor_split(3, dim=1)
        if late.size(1) == 0:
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
                  h1_summary, scale_summary, *self._extra_global_blocks(slow, fast))
        return torch.cat([F.layer_norm(block, (block.size(-1),)) for block in blocks], -1), stats

    def encode_for_classification(self, x: torch.Tensor) -> torch.Tensor:
        c = x.size(-1)
        channels = torch.ones(c, device=x.device, dtype=torch.bool)
        rep = self.model.encode(x, visible=None, graphs=False)
        global_repr, _ = self._format_v18_global_repr(rep, channels)
        return global_repr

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
        global_repr, stats = self._format_v18_global_repr(rep, channels)
        return {
            "global_repr": global_repr,
            "channel_repr": rep["h_L2"].flatten(2).float(),
            "norm_stats": stats,
        }


class DynaStateV19Adapter(DynaStateV18Adapter):
    """Pure JEPA with richer EMA readouts and masked latent anomaly scoring."""

    name = "dynastate_v1_9"
    default_v19_mode = True

    @staticmethod
    def _fast_temporal_pyramid(fast):
        if fast.size(1) == 0:
            return fast.new_zeros((fast.size(0), 5 * fast.size(-1)))
        early, mid, late = fast.tensor_split(3, dim=2)
        if late.size(2) == 0:
            mid, late = fast.mean(2, keepdim=True), mid
        early, mid, late = early.mean(2), mid.mean(2), late.mean(2)
        change = late - early
        return torch.cat((early.mean(1), mid.mean(1), late.mean(1), change.mean(1),
                          change.std(1, unbiased=False)), dim=-1)

    @staticmethod
    def _channel_coupling(fast):
        b, c = fast.shape[:2]
        if c < 2:
            return fast.new_zeros((b, 8))
        vectors = fast.flatten(2)
        if c > 64:
            variance = vectors.var(dim=-1, unbiased=False)
            ranked = variance.topk(65, dim=1)
            indices = ranked.indices[:, :64].clone()
            cutoff = ranked.values[:, 63]
            for row in (cutoff == ranked.values[:, 64]).nonzero(as_tuple=True)[0].tolist():
                # Break ties by vector content, independent of input channel order.
                higher = (variance[row] > cutoff[row]).nonzero(as_tuple=True)[0]
                tied = (variance[row] == cutoff[row]).nonzero(as_tuple=True)[0]
                _, order = torch.unique(vectors[row, tied], sorted=True, dim=0, return_inverse=True)
                indices[row] = torch.cat((higher, tied[order.argsort()[:64 - higher.numel()]]))
            vectors = vectors.gather(1, indices[..., None].expand(-1, -1, vectors.size(-1)))
            c = 64
        unit = F.normalize(vectors, dim=-1)
        pairs = torch.triu_indices(c, c, offset=1, device=fast.device)
        corr = (unit @ unit.transpose(1, 2))[:, pairs[0], pairs[1]]
        moments = torch.stack((corr.mean(1), corr.std(1, unbiased=False), corr.amin(1), corr.amax(1)), dim=1)
        quantiles = torch.quantile(corr, corr.new_tensor([0.1, 0.25, 0.75, 0.9]), dim=1).T
        return torch.cat((moments, quantiles), dim=1)

    def _extra_global_blocks(self, slow, fast):
        with torch.autocast(slow.device.type, enabled=False):
            spec = torch.fft.rfft(slow, dim=1)
            energy = (spec.real.square() + spec.imag.square() + 1e-8).sqrt().log1p()
            spectral = F.adaptive_avg_pool1d(energy.mean(-1).unsqueeze(1), 8).squeeze(1)
            coupling = self._channel_coupling(fast)
        return self._fast_temporal_pyramid(fast), torch.cat((spectral, coupling), dim=-1)

    @torch.no_grad()
    def latent_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        x = x.to(self.device)
        ema_rep = self.model.target_encoder(x, visible=None, graphs=False, target_mode=True)
        target = self.model.target_latents(ema_rep).float()
        positions = torch.arange(target.size(2), device=x.device)
        even = positions.remainder(2) == 0
        vis_even = even.view(1, 1, -1).expand_as(target[..., 0])
        err_patch = torch.zeros_like(target[..., 0])
        for visible in (vis_even, ~vis_even):
            rep = self.model.encode(x, visible=visible, graphs=False)
            pred = self.model.predict(rep, positions)
            error = (pred.float() - target).square().mean(dim=-1)
            err_patch = torch.where(visible, err_patch, error)
        err = err_patch.transpose(1, 2).repeat_interleave(self.model.patch_len, dim=1)
        return torch.nan_to_num(err, nan=0.0, posinf=1e4, neginf=0.0)


class DynaStateV20Adapter(DynaStateV16Adapter):
    """v2.0 Final Flagship: Minimalist 5-loss decoupled dual-stream pure-JEPA spine
    (CI h_L2/z_fast + coupled z_slow/S_L3, soft-floor RevIN, small-batch pooled SIGReg),
    high-rank 980-D permutation-invariant readout (LN-stabilized for E2E FT),
    and in-distribution 4-block contiguous multi-depth pure-JEPA AD surprise."""

    name = "dynastate_v2_0"
    default_v20_mode = True

    def encode_for_forecast(self, x: torch.Tensor):
        rep = self.model.encode(x, visible=None, graphs=False)
        # Strictly CI-protected h_L2 patches (zero non-stationary stat_proj mean-shift or AD identity shortcut).
        return rep["h_L2"].flatten(2), rep["norm_stats"]

    def _format_v20_global_repr(self, rep, channels, *, normalize_neural_blocks: bool = False):
        b = rep["z_fast"].size(0)
        slots = rep["S_L3_slots"][:, -1].flatten(1).float()
        global_slots = rep["S_global_slots"].flatten(1).float()
        slow = rep["S_L3"].float()
        early_s, mid_s, late_s = slow.tensor_split(3, dim=1)
        if late_s.size(1) == 0:
            mid_s, late_s = slow.mean(1, keepdim=True), mid_s
        slow_pyramid = torch.cat((early_s.mean(1), mid_s.mean(1), late_s.mean(1)), dim=-1)

        fast = rep["z_fast"][:, channels].float()
        h1 = rep["h_L1"][:, channels].float()
        stats = tuple(stat.float() for stat in rep["norm_stats"])
        mu, sd = stats
        if fast.size(1):
            early_f, mid_f, late_f = fast.tensor_split(3, dim=2)
            if late_f.size(2) == 0:
                mid_f, late_f = fast.mean(2, keepdim=True), mid_f
            fast_pyramid = torch.cat(
                (
                    early_f.mean(2).mean(1),
                    mid_f.mean(2).mean(1),
                    late_f.mean(2).mean(1),
                    fast.std(2, unbiased=False).amax(1),
                ),
                dim=-1,
            )
            h1_summary = h1.mean((1, 2))
            mu_v, log_sd_v = mu[..., channels], sd[..., channels].log()
            scale_raw = torch.cat((mu_v.mean(-1), mu_v.std(-1, unbiased=False),
                                   log_sd_v.mean(-1), log_sd_v.std(-1, unbiased=False)), dim=-1)
            # Smooth asinh compression WITHOUT per-sample LayerNorm preserves absolute level & spectral slope.
            scale_summary = torch.asinh(scale_raw.clamp(-1e3, 1e3))
        else:
            fast_pyramid = fast.new_zeros((b, 4 * self.model.d_fast))
            h1_summary = h1.new_zeros((b, self.model.d_model))
            scale_summary = mu.new_zeros((b, 4))

        neural = (slots, global_slots, slow_pyramid, fast_pyramid, h1_summary)
        include_scale = bool(self.config.get("include_scale_summary", True))
        if normalize_neural_blocks:
            # Stabilizes Phase-2 E2E fine-tuning against internal covariate shift while keeping scale_summary un-LN'd.
            blocks = [F.layer_norm(blk, (blk.size(-1),)) for blk in neural]
            if include_scale:
                blocks.append(scale_summary)
            return torch.cat(blocks, dim=-1), stats
        # Frozen probes / Moat / AD keep raw high-rank magnitudes (downstream probes fit train-only standardization).
        if include_scale:
            return torch.cat((*neural, scale_summary), dim=-1), stats
        return torch.cat(neural, dim=-1), stats

    def encode_for_classification(self, x: torch.Tensor) -> torch.Tensor:
        c = x.size(-1)
        channels = torch.ones(c, device=x.device, dtype=torch.bool)
        rep = self.model.encode(x, visible=None, graphs=False)
        global_repr, _ = self._format_v20_global_repr(rep, channels, normalize_neural_blocks=True)
        return global_repr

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
        global_repr, stats = self._format_v20_global_repr(rep, channels, normalize_neural_blocks=False)
        return {
            "global_repr": global_repr,
            "channel_repr": rep["h_L2"].flatten(2).float(),
            "norm_stats": stats,
        }

    @torch.no_grad()
    def latent_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """In-distribution 4-block contiguous temporal multi-depth pure-JEPA prediction surprise."""
        self.model.eval()
        x = x.to(self.device)
        ema_rep = self.model.target_encoder(x, visible=None, graphs=False, target_mode=True)
        target_latent = self.model.target_latents(ema_rep).float()
        target_tok = F.layer_norm(ema_rep["tok"].float(), (self.model.d_model,))
        target_h1 = F.layer_norm(ema_rep["h_L1"].float(), (self.model.d_model,))
        b, c, p, _ = target_latent.shape
        positions = torch.arange(p, device=x.device)
        n_blocks = min(4, max(2, p))
        err_patch = torch.zeros((b, c, p), device=x.device, dtype=torch.float32)
        for block in positions.tensor_split(n_blocks):
            if block.numel() == 0:
                continue
            vis_1d = torch.ones(p, device=x.device, dtype=torch.bool)
            vis_1d[block] = False
            visible = vis_1d.view(1, 1, p).expand(b, c, p)
            rep = self.model.encode(x, visible=visible, graphs=False)
            pred = self.model.predict(rep, positions)
            levels = self.model.predictor.predict_levels(pred)
            err = (
                0.50 * (levels["latent"].float() - target_latent).square().mean(dim=-1)
                + 0.25 * (levels["h_L1"].float() - target_h1).square().mean(dim=-1)
                + 0.25 * (levels["tok"].float() - target_tok).square().mean(dim=-1)
            )
            err_patch = torch.where(visible, err_patch, err)
        err_full = err_patch.transpose(1, 2).repeat_interleave(self.model.patch_len, dim=1)
        return torch.nan_to_num(err_full, nan=0.0, posinf=1e4, neginf=0.0)


class DynaStateV21Adapter(DynaStateV20Adapter):
    """v2.1 Flagship: Calibrated small-batch SIGReg, stat-free disp_loss, wide-band Koopman,
    and zero-initialized stat-free S_L3 -> h_out macro-state feedback."""

    name = "dynastate_v2_1"
    default_v21_mode = True

    def encode_for_forecast(self, x: torch.Tensor):
        rep = self.model.encode(x, visible=None, graphs=False)
        return rep["h_out"].flatten(2), rep["norm_stats"]

    @torch.no_grad()
    def encode(self, x, visible_idx=None):
        out = super().encode(x, visible_idx=visible_idx)
        return out


class DynaStateV21RandomAdapter(DynaStateV21Adapter):
    """Same-backbone Random Init (w/o JEPA pretraining) control for DynaState-JEPA v2.1."""

    name = "dynastate_v2_1_random"

    def __init__(self, num_channels: int, context_len: int = 336, config=None, seed: int = 42) -> None:
        cfg = dict(config or {})
        cfg["random_init"] = True
        super().__init__(num_channels=num_channels, context_len=context_len, config=cfg, seed=seed)


class DynaStateV22Adapter(DynaStateV21Adapter):
    """v2.2 Flagship (Direction 1 + Direction 2):
    - Direction 1 (MTSAD): 4th-order Butterworth HybridRevIN (preserves flat/DC anomaly levels
      while staying 96-99.9% shift-invariant on continuous series), active stuck-sensor inclusion
      in SparseLagGraphAttention, and 100% pure-JEPA dual-axis (temporal-block + cross-channel
      leave-group-out) latent anomaly scoring.
    - Direction 2 (UEA): Stage-1 mask-aware multi-scale LocalDWConvGate + permutation-invariant
      pure-neural temporal max-pool, macro-state drift slope, and cross-channel dispersion readout.
    """

    name = "dynastate_v2_2"
    default_v22_mode = True

    def _format_v20_global_repr(self, rep, channels, *, normalize_neural_blocks: bool = False):
        b = rep["z_fast"].size(0)
        slots = rep["S_L3_slots"][:, -1].flatten(1).float()
        global_slots = rep["S_global_slots"].flatten(1).float()
        slow = rep["S_L3"].float()
        early_s, mid_s, late_s = slow.tensor_split(3, dim=1)
        if late_s.size(1) == 0:
            mid_s, late_s = slow.mean(1, keepdim=True), mid_s
        slow_pyramid = torch.cat(
            (
                early_s.mean(1),
                mid_s.mean(1),
                late_s.mean(1),
                slow.amax(1),
                slow.std(1, unbiased=False),
                late_s.mean(1) - early_s.mean(1),
            ),
            dim=-1,
        )

        fast = rep["z_fast"][:, channels].float()
        h1 = rep["h_L1"][:, channels].float()
        stats = tuple(stat.float() for stat in rep["norm_stats"])
        mu, sd = stats
        if fast.size(1):
            early_f, mid_f, late_f = fast.tensor_split(3, dim=2)
            if late_f.size(2) == 0:
                mid_f, late_f = fast.mean(2, keepdim=True), mid_f
            fast_t_max = fast.amax(2)
            fast_pyramid = torch.cat(
                (
                    early_f.mean(2).mean(1),
                    mid_f.mean(2).mean(1),
                    late_f.mean(2).mean(1),
                    fast.std(2, unbiased=False).amax(1),
                    fast_t_max.mean(1),
                    fast_t_max.amax(1),
                    fast.mean(2).std(1, unbiased=False),
                ),
                dim=-1,
            )
            h1_summary = torch.cat(
                (
                    h1.mean((1, 2)),
                    h1.amax(2).mean(1),
                    h1.mean(2).std(1, unbiased=False),
                ),
                dim=-1,
            )
            mu_v, log_sd_v = mu[..., channels], sd[..., channels].log()
            scale_raw = torch.cat(
                (
                    mu_v.mean(-1),
                    mu_v.std(-1, unbiased=False),
                    log_sd_v.mean(-1),
                    log_sd_v.std(-1, unbiased=False),
                ),
                dim=-1,
            )
            scale_summary = torch.asinh(scale_raw.clamp(-1e3, 1e3))
        else:
            fast_pyramid = fast.new_zeros((b, 7 * self.model.d_fast))
            h1_summary = h1.new_zeros((b, 3 * self.model.d_model))
            scale_summary = mu.new_zeros((b, 4))

        neural = (slots, global_slots, slow_pyramid, fast_pyramid, h1_summary)
        include_scale = bool(self.config.get("include_scale_summary", True))
        if normalize_neural_blocks:
            blocks = [F.layer_norm(blk, (blk.size(-1),)) for blk in neural]
            if include_scale:
                blocks.append(scale_summary)
            return torch.cat(blocks, dim=-1), stats
        if include_scale:
            return torch.cat((*neural, scale_summary), dim=-1), stats
        return torch.cat(neural, dim=-1), stats

    @torch.no_grad()
    def latent_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """100% Pure-JEPA Dual-Axis In-Distribution Anomaly Surprise:
        Axis 1: 4-block contiguous temporal masking surprise (catches dynamics/frequency/spike faults).
        Axis 2: 4-group cross-channel leave-group-out surprise via Causal Lag-Graph + S_L3
                (catches single/multi-sensor sustained DC plateaus & relational coupling breaks).
        """
        self.model.eval()
        x = x.to(self.device)
        ema_rep = self.model.target_encoder(x, visible=None, graphs=False, target_mode=True)
        target_latent = self.model.target_latents(ema_rep).float()
        target_tok = F.layer_norm(ema_rep["tok"].float(), (self.model.d_model,))
        target_h1 = F.layer_norm(ema_rep["h_L1"].float(), (self.model.d_model,))
        b, c, p, _ = target_latent.shape
        positions = torch.arange(p, device=x.device)

        def _multi_depth_err(visible: torch.Tensor) -> torch.Tensor:
            rep = self.model.encode(x, visible=visible, graphs=False)
            pred = self.model.predict(rep, positions)
            levels = self.model.predictor.predict_levels(pred)
            return (
                0.50 * (levels["latent"].float() - target_latent).square().mean(dim=-1)
                + 0.25 * (levels["h_L1"].float() - target_h1).square().mean(dim=-1)
                + 0.25 * (levels["tok"].float() - target_tok).square().mean(dim=-1)
            )

        # Axis 1: 4-block contiguous temporal masking
        n_blocks = min(4, max(2, p))
        err_temp = torch.zeros((b, c, p), device=x.device, dtype=torch.float32)
        for block in positions.tensor_split(n_blocks):
            if block.numel() == 0:
                continue
            vis_1d = torch.ones(p, device=x.device, dtype=torch.bool)
            vis_1d[block] = False
            visible = vis_1d.view(1, 1, p).expand(b, c, p)
            err_temp = torch.where(visible, err_temp, _multi_depth_err(visible))

        # Axis 2: 4-group deterministic cross-channel leave-group-out masking
        if c >= 4:
            n_groups = 4
            ch_idx = torch.arange(c, device=x.device)
            err_cross = torch.zeros((b, c, p), device=x.device, dtype=torch.float32)
            for g in range(n_groups):
                vis_ch = (ch_idx % n_groups) != g
                visible = vis_ch.view(1, c, 1).expand(b, c, p)
                err_cross = torch.where(visible, err_cross, _multi_depth_err(visible))
            # Root-scale fusion balances temporal & cross-channel surprise on linear error units
            err_patch = 0.50 * err_temp.clamp_min(0.0).sqrt() + 0.50 * err_cross.clamp_min(0.0).sqrt()
        else:
            err_patch = err_temp.clamp_min(0.0).sqrt()

        err_full = err_patch.transpose(1, 2).repeat_interleave(self.model.patch_len, dim=1)
        return torch.nan_to_num(err_full, nan=0.0, posinf=1e4, neginf=0.0)
