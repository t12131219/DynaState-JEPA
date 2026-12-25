"""Online and output-masked EMA encoders for DynaState-JEPA."""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from ..losses.objectives import MaskGenerator, compute_mvp_loss
from ..losses.sigreg import SIGRegLoss
from .lag_graph import SparseLagGraphAttention
from .layers import (AttentivePMA, CausalMicroTCN, HyperspherePrototypeHead, LatentSLS,
                     LegacyAttentivePMA, LocalDWConvGate, MaskedSTARCore, MovingAvgDecomp,
                     MultiScaledScalarEncoder, MultiScaleDilatedTCN, RevIN,
                     SpectralPeriodicResidual, TemporalBlock)
from .predictor import DeltaTAdaLNPredictor


class BNProjector(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, width), nn.BatchNorm1d(width))

    def forward(self, x):
        if self.training and x.size(0) == 1:
            return self.net(torch.cat((x, x), dim=0))[:1]
        return self.net(x)


class HiddenBNProjector(nn.Module):
    def __init__(self, d_in, hidden_mult=4, d_out=None):
        super().__init__()
        hidden = hidden_mult * d_in
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.BatchNorm1d(hidden),
                                 nn.GELU(), nn.Linear(hidden, d_in if d_out is None else d_out))

    def forward(self, x):
        # Share the hidden BatchNorm statistics while retaining the input axes.
        flat = x.flatten(0, -2)
        if self.training and flat.size(0) == 1:
            flat = flat.expand(2, -1)
            return self.net(flat)[:1].reshape(*x.shape[:-1], -1)
        return self.net(flat).reshape(*x.shape[:-1], -1)


class GradScale(nn.Module):
    def __init__(self, scale=.25):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x.detach() + self.scale * (x - x.detach())


class AuxReconDecoder(nn.Sequential):
    def __init__(self, d_model, patch_len):
        super().__init__(GradScale(), nn.Linear(d_model, d_model // 2),
                         nn.GELU(), nn.Linear(d_model // 2, patch_len))


class Encoder(nn.Module):
    def __init__(self, seq_len, patch_len, d_model, d_slow, n_heads, top_k,
                 lag_window, use_lag_graph, use_loo_mask, causal_lag: bool = True,
                 use_innovation: bool = True, n_slots: int = 1, *, legacy_pma: bool = False,
                 use_freq_residual: bool = False, v15_mode: bool = False,
                 v16_mode: bool = False, v17_mode: bool = False,
                 v18_mode: bool = False, v19_mode: bool = False,
                 v20_mode: bool = False, v21_mode: bool = False, v22_mode: bool = False,
                 use_state_gate: bool = True,
                 use_spectral_residual: bool = True,
                 use_local_conv: bool = True,
                 revin_gate_tau: float | None = None):
        super().__init__()
        if not isinstance(n_slots, int) or n_slots < 1:
            raise ValueError("n_slots must be a positive integer")
        if legacy_pma and n_slots != 1:
            raise ValueError("The legacy PMA exports one state slot")
        self.patch_len, self.d_slow = patch_len, d_slow
        self.v22_mode = v22_mode
        self.v21_mode = v21_mode = v21_mode or v22_mode
        self.v20_mode = v20_mode = v20_mode or v21_mode
        self.v19_mode = v19_mode
        self.v18_mode = v18_mode = v18_mode or v19_mode
        self.v17_mode = v17_mode = v17_mode or v18_mode
        v16_mode = v16_mode or v17_mode or v20_mode
        self.use_freq_residual = use_freq_residual or v15_mode or v16_mode
        self.v15_mode, self.v16_mode = v15_mode, v16_mode
        gate_tau = (0.07 if revin_gate_tau is None else float(revin_gate_tau)) if v22_mode else 0.0
        self.revin = RevIN(scale_floor=0.05 if v20_mode else 0.0, gate_tau=gate_tau, flat_floor=0.50)
        self.decomp = MovingAvgDecomp()
        self.tokenizer = MultiScaleDilatedTCN(d_model, patch_len)
        self.raw_patch_proj = nn.Linear(patch_len, d_model) if self.use_freq_residual else None
        self.raw_patch_norm = nn.LayerNorm(d_model) if v15_mode or v16_mode else None
        raw_gate = 1.0 if v17_mode and not v18_mode else (0.5 if v16_mode else 0.05)
        self.raw_patch_gate = (
            nn.Parameter(torch.full((1, 1, 1, d_model), raw_gate))
            if v15_mode or v16_mode else None
        )
        self.stage1 = nn.ModuleList(
            TemporalBlock(d_model, n_heads) for _ in range(3 if v16_mode else 2))
        if v16_mode:
            for block in self.stage1:
                block.out = nn.Sequential(block.out, nn.Dropout(0.1))
                block.ff.insert(3, nn.Dropout(0.1))
        self.local_conv_gate = LocalDWConvGate(d_model) if (v22_mode and use_local_conv) else None
        self.freq_residual = (
            SpectralPeriodicResidual(d_model, seq_len // patch_len, ac_mean_fill=v15_mode or v16_mode)
            if (self.use_freq_residual and use_spectral_residual) else None
        )
        self.stage2 = nn.ModuleList(
            SparseLagGraphAttention(d_model, seq_len, top_k, lag_window, use_loo_mask,
                                    causal_lag=causal_lag, use_innovation=use_innovation,
                                    fast_spectra=v15_mode, patch_len=patch_len,
                                    dual_band_spectra=v16_mode, tri_region_moe=v17_mode,
                                    keep_active_constants=v22_mode)
            for _ in range(2)) if use_lag_graph else nn.ModuleList()
        cross_init = -2.0 if v16_mode else (1.0 if v15_mode else 0.0)
        self.cross_mix_gate = (
            nn.Parameter(torch.full((1, 1, 1, d_model), cross_init))
            if self.use_freq_residual else None
        )
        # v2.0-beta decoupled world-state gate: keeps h_L2 CI-protected for forecasting
        # while routing richer cross-channel lag coupling into z_slow / S_L3.
        self.state_mix_gate = (
            nn.Parameter(torch.full((1, 1, 1, d_model), -0.5))
            if (v20_mode and use_state_gate and len(self.stage2)) else None
        )
        # A learned square orthogonal rotation partitions complementary subspaces.
        self.rotation = nn.Parameter(torch.zeros(d_model, d_model))
        if v17_mode:
            self.diff_patch_proj = nn.Linear(patch_len, d_model)
            self.diff_gate = nn.Parameter(torch.zeros(1, 1, 1, d_model))
            self.scalar_encoder = MultiScaledScalarEncoder()
            self.stat_proj = nn.Linear(2 * self.scalar_encoder.weight.size(-1), d_slow)
            self.star = MaskedSTARCore(d_model, deterministic_train=v18_mode)
        else:
            if v20_mode:
                self.diff_patch_proj = nn.Linear(patch_len, d_model)
                self.diff_gate = nn.Parameter(torch.zeros(1, 1, 1, d_model))
            self.stat_proj = nn.Linear(2, d_slow)
        self.pool = LegacyAttentivePMA(d_slow) if legacy_pma else AttentivePMA(d_slow, n_slots)

        if v18_mode or v20_mode:
            self.micro_tcn = CausalMicroTCN(d_model, patch_len)
            self.micro_norm = nn.LayerNorm(d_model)
            self.micro_gate = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        if v21_mode:
            # Zero-initialized stat-free macro-state feedback into h_out so forecasting
            # can adaptively consume S_L3 without RevIN leakage or high-C noise.
            self.state_fb_norm = nn.LayerNorm(d_slow)
            self.state_fb_proj = nn.Linear(d_slow, d_model)
            self.state_fb_gate = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        if v18_mode:
            self.sls = LatentSLS(d_model)
            self.prototype_head = HyperspherePrototypeHead(d_slow)

    def stem(self, raw, component=None):
        b, t, c = raw.shape
        trend, seasonal = self.decomp(raw.transpose(1, 2).reshape(b * c, t))
        if component == "trend":
            seasonal = torch.zeros_like(seasonal)
        if component == "seasonal":
            trend = torch.zeros_like(trend)
        tok = self.tokenizer(trend, seasonal).reshape(b, c, t // self.patch_len, -1)
        if self.raw_patch_proj is not None and component is None:
            raw_patches = raw.transpose(1, 2).reshape(b, c, t // self.patch_len, self.patch_len)
            proj = self.raw_patch_proj(raw_patches)
            if self.raw_patch_norm is not None and self.raw_patch_gate is not None:
                proj = self.raw_patch_gate.to(proj.dtype) * self.raw_patch_norm(proj)
            tok = tok + proj
            if self.v17_mode or self.v20_mode:
                differences = F.pad(raw_patches.diff(dim=-1), (1, 0))
                diff = self.diff_patch_proj(differences)
                tok = tok + self.diff_gate.to(diff.dtype) * diff
        if (self.v18_mode or self.v20_mode) and component is None:
            micro = self.micro_tcn(raw.transpose(1, 2).reshape(b * c, 1, t)).reshape_as(tok)
            tok = tok + self.micro_gate.to(micro.dtype) * self.micro_norm(micro)
        return tok

    def forward(self, x, visible=None, tau_s=.1, graphs=True, component=None, *,
                target_mode=False, drop_stats=False):
        b, t, c = x.shape
        p = t // self.patch_len
        if visible is None:
            visible = torch.ones((b, c, p), device=x.device, dtype=torch.bool)
        sample_visible = visible.transpose(1, 2).repeat_interleave(self.patch_len, dim=1)
        raw, stats = self.revin(x.float() if self.v16_mode else x, sample_visible)
        if self.v18_mode or self.v20_mode:
            raw = raw.clamp(-30.0, 30.0)
        tokens = self.stem(raw, component)
        tokens = tokens.masked_fill(~visible[..., None], 0)
        h = tokens.flatten(0, 1)
        vis_flat = visible.flatten(0, 1)
        for block in self.stage1:
            h = block(h, vis_flat)
        if self.local_conv_gate is not None:
            h = self.local_conv_gate(h, vis_flat)
        if self.freq_residual is not None:
            h = self.freq_residual(h, vis_flat)
        h1 = h.reshape_as(tokens)
        if self.v17_mode:
            h1, _, star_core = self.star(h1, visible, deterministic=target_mode)
            moe_losses = []
        if self.v18_mode:
            h1 = self.sls(h1, visible)
        h2, graph, lags, neighbors = h1, None, None, None
        for layer in self.stage2:
            # Whole-window RevIN statistics would expose future raw samples to prefix routing.
            routing_raw = x if layer.use_innovation or self.v17_mode else raw
            # Keep recomputable shifted banks out of the training activation budget.
            args = (h2, routing_raw, visible, tau_s, graphs)
            if self.training and torch.is_grad_enabled():
                result = checkpoint(layer, *args, use_reentrant=False, return_moe_loss=self.v17_mode)
            else:
                result = layer(*args, return_moe_loss=self.v17_mode)
            h2, graph, lags, neighbors = result[:4]
            if self.v17_mode:
                moe_losses.append(result[4])
        h2_raw = h2
        if self.cross_mix_gate is not None and len(self.stage2):
            alpha = torch.sigmoid(self.cross_mix_gate).to(h2_raw.dtype)
            h2 = h1 + alpha * (h2_raw - h1)
        with torch.autocast(x.device.type, enabled=False):
            skew = self.rotation.float() - self.rotation.float().T
            if self.v15_mode or self.v16_mode:
                # Fast exact Cayley orthogonalization: Q = (I - 0.5*A)^{-1} (I + 0.5*A)
                eye = torch.eye(skew.size(0), device=skew.device, dtype=torch.float32)
                basis = torch.linalg.solve(eye - 0.5 * skew, eye + 0.5 * skew)
            else:
                basis = torch.matrix_exp(skew)
        basis_cast = basis.to(h2.dtype)
        if self.state_mix_gate is not None and len(self.stage2):
            beta = torch.sigmoid(self.state_mix_gate).to(h2_raw.dtype)
            h_state = h1 + beta * (h2_raw - h1)
            _, fast = (h2 @ basis_cast).split([self.d_slow, h2.size(-1) - self.d_slow], dim=-1)
            slow, _ = (h_state @ basis_cast).split([self.d_slow, h_state.size(-1) - self.d_slow], dim=-1)
            z = torch.cat((slow, fast), dim=-1)
        else:
            z = h2 @ basis_cast
            slow, fast = z.split([self.d_slow, z.size(-1) - self.d_slow], dim=-1)
        slow_pure = slow
        if self.v17_mode:
            star_core = star_core @ basis.to(star_core.dtype)
            if not target_mode:
                patches = x.float().transpose(1, 2).reshape(b, c, p, self.patch_len)
                patches = patches.masked_fill(~visible[..., None], 0)
                mean = patches.mean(-1, keepdim=True)
                scale = ((patches - mean).square().mean(-1, keepdim=True) + self.revin.eps).sqrt()
                stats_emb = torch.cat((self.scalar_encoder(mean), self.scalar_encoder(scale)), -1)
                inject = visible
                if self.training:
                    inject = inject & (torch.rand((b, 1, 1), device=x.device) >= 0.5)
                slow = slow + self.stat_proj(stats_emb.to(slow.dtype)).masked_fill(~inject[..., None], 0)
        elif not (self.v16_mode and target_mode):
            mean, scale = stats
            ch_visible = visible.any(dim=-1)
            if self.v20_mode:
                if self.training and drop_stats:
                    ch_visible = ch_visible & (torch.rand((b, 1), device=x.device) >= 0.25)
            elif self.v16_mode and self.training:
                ch_visible = ch_visible & (torch.rand((b, 1), device=x.device) >= 0.5)
            stat_vec = torch.stack((mean.squeeze(1).clamp(-20., 20.),
                                    scale.squeeze(1).clamp(1e-4, 20.).log()), dim=-1)
            stat_emb = self.stat_proj(stat_vec.to(slow.dtype)) * ch_visible[..., None].to(slow.dtype)
            slow = slow + stat_emb[:, :, None, :]
        by_time = slow.transpose(1, 2)
        patch_slots, patch_slot_attn = self.pool(by_time, visible.transpose(1, 2), return_slots=True)
        global_slots, _ = self.pool(slow.flatten(1, 2), visible.flatten(1, 2), return_slots=True)
        h_out = h2
        if self.v21_mode:
            pure_slots, _ = self.pool(slow_pure.transpose(1, 2), visible.transpose(1, 2), return_slots=True)
            if pure_slots.size(-2) == 1:
                ctx_slow = pure_slots.squeeze(-2)[:, None].expand_as(slow_pure)
            else:
                by_patch_pure = slow_pure.masked_fill(~visible[..., None], 0).transpose(1, 2)
                slot_logits = (by_patch_pure @ pure_slots.transpose(-1, -2)).float() / math.sqrt(self.d_slow)
                affinity = slot_logits.softmax(-1).to(pure_slots.dtype)
                personalized = (affinity @ pure_slots).transpose(1, 2)
                ctx_slow = torch.where(visible[..., None], personalized, pure_slots.mean(-2)[:, None])
            fb = self.state_fb_proj(self.state_fb_norm(ctx_slow))
            h_out = h2 + torch.tanh(self.state_fb_gate).to(h2.dtype) * fb
        rep = dict(tok=tokens, h_L1=h1, h_L2=h2, h_out=h_out,
                    z_slow=slow, z_slow_pure=slow_pure, z_fast=fast, S_L3=patch_slots.mean(-2),
                    S_global=global_slots.mean(-2), S_L3_slots=patch_slots,
                    S_global_slots=global_slots, slot_attn=patch_slot_attn,
                    G=graph, tau_hat=lags, neighbors=neighbors,
                    visible=visible, norm_stats=stats)
        if self.v17_mode:
            moe_loss = torch.stack(moe_losses).mean() if moe_losses else z.new_zeros(())
            rep.update(star_core=star_core, moe_loss=moe_loss)
        return rep


class LatentIdempotentLoss(nn.Module):
    """Compare the online and teacher patch spectra over the same visible support."""

    def forward(self, online, target, visible):
        def spectrum(tokens):
            tokens = tokens.float().masked_fill(~visible[..., None], 0)
            spec = torch.fft.rfft(tokens, dim=2)
            log_magnitude = (spec.real.square() + spec.imag.square() + 1e-8).sqrt().log1p()
            return F.normalize(log_magnitude, dim=2, eps=1e-6)

        with torch.autocast(online.device.type, enabled=False):
            difference = spectrum(online) - spectrum(target.detach())
            per_channel = difference.square().mean((2, 3))
            return per_channel.sum() / visible.any(dim=2).sum().clamp_min(1)


class DynaStateJEPA(nn.Module):
    def __init__(self, seq_len=128, patch_len=8, d_model=128, d_slow=48, d_fast=80,
                 d_pred=64, n_heads=4, top_k=4, lag_window=3, use_lag_graph=True,
                 use_subspace_binding=True, sigreg_scope="fast_only", use_recon=True,
                 use_loo_mask=True, sig_weight=.05, sig_slices=32, use_delta=True,
                 cross_channel_masks=True, causal_lag: bool = True,
                 sig_grad_scale: float = .25, normalize_by_batch: bool = True,
                 use_innovation: bool = True, n_slots: int = 1, *, legacy_pma: bool = False,
                 use_freq_residual: bool = False, v15_mode: bool = False,
                 slot_ortho_weight: float = 0.0, v16_mode: bool = False, v17_mode: bool = False,
                 v18_mode: bool = False, v19_mode: bool = False, v20_mode: bool = False,
                 v21_mode: bool = False, v22_mode: bool = False,
                 use_state_gate: bool = True, use_spectral_residual: bool = True,
                 use_koopman_disp: bool = True, use_local_conv: bool = True,
                 revin_gate_tau: float | None = None):
        super().__init__()
        if (min(seq_len, patch_len, d_model, d_pred, n_heads, d_slow, d_fast, top_k) < 1
                or seq_len % patch_len or seq_len // patch_len < 2 or lag_window < 0
                or d_slow + d_fast != d_model or d_model % (2 * n_heads)
                or d_pred % n_heads or sigreg_scope not in {"fast_only", "all", "none"}):
            raise ValueError("Incompatible model dimensions or SIGReg scope")
        self.seq_len, self.patch_len = seq_len, patch_len
        self.d_model, self.d_slow, self.d_fast = d_model, d_slow, d_fast
        self.n_slots, self.legacy_pma = n_slots, legacy_pma
        self.v22_mode = v22_mode
        self.v21_mode = v21_mode = v21_mode or v22_mode
        self.v20_mode = v20_mode = v20_mode or v21_mode
        self.v19_mode = v19_mode
        self.v18_mode = v18_mode = v18_mode or v19_mode
        self.v17_mode = v17_mode = v17_mode or v18_mode
        v16_mode = v16_mode or v17_mode or v20_mode
        self.use_freq_residual = use_freq_residual or v15_mode or v16_mode
        self.v15_mode, self.v16_mode = v15_mode, v16_mode
        self.slot_ortho_weight = (
            0.02 if v16_mode else
            (slot_ortho_weight if slot_ortho_weight > 0 else (0.02 if v15_mode else 0.0))
        )
        self.use_recon = use_recon and not v16_mode
        self.rec_weight = 0.0 if v16_mode else 0.5
        self.supports_transition = True
        self.channel_independent = False
        self.use_subspace_binding, self.sigreg_scope = use_subspace_binding, sigreg_scope
        self.sig_weight = sig_weight
        self.use_koopman_disp = use_koopman_disp
        self.encoder = Encoder(seq_len, patch_len, d_model, d_slow, n_heads, top_k,
                               lag_window, use_lag_graph, use_loo_mask, causal_lag=causal_lag,
                               use_innovation=use_innovation, n_slots=n_slots, legacy_pma=legacy_pma,
                               use_freq_residual=self.use_freq_residual, v15_mode=v15_mode,
                               v16_mode=v16_mode, v17_mode=v17_mode, v18_mode=v18_mode,
                               v19_mode=v19_mode, v20_mode=v20_mode, v21_mode=v21_mode,
                               v22_mode=v22_mode,
                               use_state_gate=use_state_gate,
                               use_spectral_residual=use_spectral_residual,
                               use_local_conv=use_local_conv,
                               revin_gate_tau=revin_gate_tau)
        if v18_mode:
            self.idempotent_loss = LatentIdempotentLoss()
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False).eval()
        self.predictor = DeltaTAdaLNPredictor(
            d_model, d_slow, d_fast, d_pred, n_heads, use_delta,
            permutation_equivariant=v15_mode or v16_mode, unclamped_horizon=v16_mode,
            dropout=0.1 if v16_mode else 0.0, multi_depth=v16_mode, context_head=v16_mode,
            koopman_prior=v17_mode or (v20_mode and use_koopman_disp),
            wide_freq=v21_mode)
        if v16_mode:
            self.projector = HiddenBNProjector(d_fast)
            self.slow_projector = HiddenBNProjector(d_slow)
            self.sig_grad_scale = None
            self.sigreg = SIGRegLoss(slices=256, half_interval=True, normalize_by_batch=False)
        else:
            self.projector = (BNProjector(d_fast if sigreg_scope == "fast_only" else d_model)
                              if sigreg_scope != "none" else None)
            self.sig_grad_scale = GradScale(sig_grad_scale)
            self.sigreg = SIGRegLoss(sig_slices, normalize_by_batch=normalize_by_batch)
        self.recon = AuxReconDecoder(d_model, patch_len) if self.use_recon else None
        self.mask_generator = MaskGenerator(gamma=use_loo_mask, cross_channel=cross_channel_masks,
                                            proportional_mask=v15_mode or v16_mode,
                                            suffix_prob=0.5 if v15_mode or v16_mode else 0.0)

    @property
    def recon_decoder(self):
        return self.recon

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    @torch.no_grad()
    def update_ema(self, momentum=.996):
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            target.lerp_(online, 1 - momentum)

    def encode(self, x, visible=None, tau_s=.1, graphs=True, *, drop_stats=False):
        if x.ndim != 3 or x.size(1) != self.seq_len:
            raise ValueError(f"Expected [batch, {self.seq_len}, channels]")
        return self.encoder(x, visible, tau_s, graphs, drop_stats=drop_stats)

    def predict(self, rep, positions, short=1, long=4, delta_override=None):
        visible = rep["visible"]
        slow, fast = rep["z_slow"], rep["z_fast"]
        if self.channel_independent:
            return self.predictor(rep["h_L2"], visible, positions, "all", short, delta_override)
        if not self.use_subspace_binding:
            h = rep["h_L2"]
            count = visible.sum(1, keepdim=True).clamp_min(1)[..., None]
            state = (h * visible[..., None]).sum(1, keepdim=True) / count
            fallback = rep["star_core"][:, None] if self.v17_mode else state
            tokens = torch.where(visible[..., None], h + state, fallback)
            system_visible = visible.any(dim=1, keepdim=True).expand_as(visible)
            return self.predictor(tokens, system_visible, positions, "all", short, delta_override)
        # Give hidden receivers access to the fast states of visible channels.
        if self.v17_mode:
            fallback = rep["star_core"][:, None, :, self.d_slow:]
        else:
            count = visible.sum(1, keepdim=True).clamp_min(1)[..., None]
            system_fast = (fast * visible[..., None]).sum(1, keepdim=True) / count
            fallback = system_fast + fast if len(self.encoder.stage2) else system_fast
        fast = torch.where(visible[..., None], fast, fallback)
        if self.n_slots == 1:
            slow = rep["S_L3"][:, None].expand_as(slow)
        else:
            # Slot affinities use only visible receiver tokens. Hidden receivers
            # share the mean state of the slots pooled from visible sources.
            patch_slots = rep["S_L3_slots"]
            by_patch = slow.masked_fill(~visible[..., None], 0).transpose(1, 2)
            slot_logits = (by_patch @ patch_slots.transpose(-1, -2)).float() / math.sqrt(self.d_slow)
            affinity = slot_logits.softmax(-1).to(patch_slots.dtype)
            personalized = (affinity @ patch_slots).transpose(1, 2)
            slow = torch.where(visible[..., None], personalized, rep["S_L3"][:, None])
        visible = visible.any(dim=1, keepdim=True).expand_as(visible)
        return torch.cat((self.predictor(slow, visible, positions, "slow", long, delta_override),
                          self.predictor(fast, visible, positions, "fast", short, delta_override)), dim=-1)

    def target_latents(self, rep, long=4):
        if self.v16_mode:
            slow_src = rep.get("z_slow_pure", rep["z_slow"]) if self.v21_mode else rep["z_slow"]
            latent = torch.cat((slow_src, rep["z_fast"]), dim=-1)
            return F.layer_norm(latent.float(), (self.d_model,))
        if not self.use_subspace_binding:
            target = rep["h_L2"]
            return F.layer_norm(target, (target.size(-1),))
        slow, fast = rep["z_slow"], rep["z_fast"]
        b, c, p, d = slow.shape
        if self.v15_mode:
            # Cap physical smoothing window to <= 24 steps regardless of patch_len (prevents 48h smearing at patch_len=12).
            kernel = max(2, min(long, p, max(2, round(16.0 / self.patch_len))))
        else:
            kernel = min(long, p)
        slow = slow.reshape(b * c, p, d).transpose(1, 2)
        slow = F.avg_pool1d(F.pad(slow, (kernel - 1, 0), mode="replicate"), kernel, stride=1)
        slow = slow.transpose(1, 2).reshape(b, c, p, d)
        return torch.cat((F.layer_norm(slow, (d,)), F.layer_norm(fast, (self.d_fast,))), dim=-1)

    def _per_timestep_sigreg(self, samples, projector, effective_batch: int | None = None):
        if samples.size(0) == 0:
            return samples.new_zeros(())
        projected = projector(samples)
        # Bound characteristic-function activations while retaining a full batch per group.
        total = projected.new_zeros((), dtype=torch.float32)
        for group in projected.split(8):
            if torch.is_grad_enabled():
                value = checkpoint(self.sigreg, group, effective_batch, use_reentrant=False)
            else:
                value = self.sigreg(group, effective_batch=effective_batch)
            total = total + group.size(0) * value
        return total / projected.size(0)

    def _v16_losses(self, rep, ema, pred, visible, selected, progress, sig_weight):
        levels = self.predictor.predict_levels(pred)
        target = self.target_latents(ema)
        targets = {name: F.layer_norm(ema[name].float(), (self.d_model,))
                   for name in ("tok", "h_L1")}
        targets["latent"] = target

        def token_loss(prediction, truth):
            return F.smooth_l1_loss(prediction.float(), truth, reduction="none").mean(-1)

        masked = [token_loss(levels[name][selected], truth[selected]).sum()
                  for name, truth in targets.items()]
        pred_loss = torch.stack(masked).mean() / selected.sum().clamp_min(1)
        positions = torch.arange(visible.size(-1), device=visible.device)
        distances = (positions[:, None] - positions).abs().float()
        nearest = distances.masked_fill(~selected[:, :, None, :], torch.inf).amin(-1)
        # Fully visible channels use the nearest masked patch in the window.
        nearest = torch.where(selected.any(-1, keepdim=True), nearest,
                              distances.masked_fill(~selected.any(1)[:, None, :], torch.inf)
                              .amin(-1)[:, None])
        ctx_weight = 0.35 * min(1.0, max(0.0, (progress - 0.15) / 0.20))
        context = token_loss(levels["context"][visible], target[visible])
        ctx_loss = (context * (ctx_weight / nearest[visible].clamp_min(1).sqrt())).sum()
        ctx_loss = ctx_loss / visible.sum().clamp_min(1)

        slots = rep["S_L3_slots"].float()
        slot_target = F.layer_norm(ema["S_L3_slots"].float(), (self.d_slow,))
        slot_alignment = F.smooth_l1_loss(slots, slot_target)
        normalized = F.normalize(slots, dim=-1)
        gram = normalized @ normalized.transpose(-1, -2)
        eye = torch.eye(self.n_slots, device=slots.device)
        slot_ortho = (gram - eye).square().mean() if self.n_slots > 1 else slots.new_zeros(())

        b_size = visible.size(0)
        if self.v21_mode and b_size < 16 and self.n_slots > 1:
            # Pool (B * n_slots) for lower Epps-Pulley variance, calibrated to independent b_size
            # to avoid 4x penalty inflation on small-batch high-channel runs (e.g., traffic B=8).
            slow_samples = slots.permute(1, 0, 2, 3).flatten(1, 2)  # [P, B*M_s, d_slow]
            slow_sig = self._per_timestep_sigreg(slow_samples, self.slow_projector, effective_batch=b_size)
        elif self.v20_mode and b_size < 16 and self.n_slots > 1:
            # Pool (B * n_slots) only on small-batch runs (e.g. traffic B=8 -> N_eff=32) for low-variance SIGReg.
            slow_samples = slots.permute(1, 0, 2, 3).flatten(1, 2)  # [P, B*M_s, d_slow]
            slow_sig = self._per_timestep_sigreg(slow_samples, self.slow_projector)
        else:
            slow_sig = self._per_timestep_sigreg(slots.mean(-2).transpose(0, 1), self.slow_projector)
        patch_visible = visible.permute(2, 0, 1)
        # Omit timesteps that cannot supply one visible fast token for every batch row.
        complete = patch_visible.any(-1).all(-1)
        patch_visible = patch_visible[complete]
        fast = rep["z_fast"].permute(2, 0, 1, 3)[complete]
        if fast.size(0):
            count = min(4, fast.size(2))
            order = torch.rand_like(patch_visible, dtype=torch.float32).masked_fill(
                ~patch_visible, -1).topk(count, dim=-1).indices
            # Reuse a visible draw if fewer than count channels are available.
            order = torch.where(patch_visible.gather(-1, order), order, order[..., :1])
            fast = fast.gather(2, order[..., None].expand(-1, -1, -1, self.d_fast))
            if (self.v20_mode and not self.v21_mode) and b_size < 16:
                # Legacy v2.0 behavior: pool (B * count) on small-batch runs.
                fast = fast.flatten(1, 2)  # [P_c, B*count, d_fast]
            else:
                # v2.1 keeps fast SIGReg independent across batch (no cross-channel isotropy distortion).
                fast = fast.transpose(1, 2).flatten(0, 1)
        else:
            fast = fast.new_empty((0, b_size, self.d_fast))
        fast_sig = self._per_timestep_sigreg(fast, self.projector)
        sig = (slow_sig + fast_sig) / 2
        loss = pred_loss + ctx_loss + slot_alignment + sig_weight * sig
        loss = loss + self.slot_ortho_weight * slot_ortho
        return dict(loss=loss, pred_loss=pred_loss, sigreg_loss=sig,
                    recon_loss=loss.new_zeros(()), slot_ortho_loss=slot_ortho,
                    context_loss=ctx_loss, slot_alignment_loss=slot_alignment), target

    def _compute_disp_loss(self, rep, pred, target, selected):
        visible = rep["visible"]
        positions = torch.arange(visible.size(-1), device=pred.device)
        previous = positions.masked_fill(~visible, -1).cummax(-1).values
        previous = F.pad(previous[..., :-1], (1, 0), value=-1)
        future = selected & ~visible & (previous >= 0)
        anchor = previous.clamp_min(0)[..., None].expand_as(pred)
        online = self.target_latents(rep).gather(2, anchor)
        teacher = target.gather(2, anchor)
        displacement = F.smooth_l1_loss((pred.float() - online)[future],
                                        (target - teacher).detach()[future], reduction="sum")
        return displacement / (future.sum().clamp_min(1) * self.d_model)

    def _v17_losses(self, x, rep, ema, pred, target, selected):
        displacement = self._compute_disp_loss(rep, pred, target, selected)

        slots = rep["S_global_slots"].float()
        soft_inst = slots.new_zeros(())
        if x.size(0) > 2:
            with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
                normalized, _ = self.encoder.revin(x.float())
                channels = normalized.permute(2, 0, 1)
                distances = torch.cdist(channels, channels).mean(0)
                diagonal = torch.eye(x.size(0), device=x.device, dtype=torch.bool)
                distances = distances.masked_fill(diagonal, torch.inf)
                values, neighbors = distances.topk(min(3, x.size(0) - 1), largest=False)
                tau = 1.0
                weights = (-values / tau).softmax(-1)
                teacher_slots = ema["S_global_slots"].float()[neighbors]
                soft_target = (weights[..., None, None] * teacher_slots).sum(1)
            soft_inst = F.smooth_l1_loss(slots, soft_target)
        return dict(moe_loss=rep["moe_loss"], disp_loss=displacement, soft_inst_loss=soft_inst)

    def _v18_losses(self, rep, ema, visible, progress):
        online_log_probs = self.encoder.prototype_head(rep["S_L3"]).log_softmax(dim=-1)
        with torch.no_grad():
            target_log_probs = self.target_encoder.prototype_head(ema["S_L3"]).log_softmax(dim=-1)
        valid = visible.any(dim=1)
        count = valid.sum().clamp_min(1)
        kl = F.kl_div(online_log_probs, target_log_probs, reduction="none", log_target=True).sum(-1)
        consistency = kl.masked_fill(~valid, 0).sum() / count
        usage = online_log_probs.exp().masked_fill(~valid[..., None], 0).sum((0, 1)) / count
        # KL to uniform penalizes collapsed batch-level prototype usage.
        balance = (usage * (usage * usage.numel()).clamp_min(1e-8).log()).sum()
        proto_loss = consistency + balance

        aux_weight = 0.02 if self.v19_mode else 0.05
        idem_w = aux_weight * min(1.0, max(0.0, (progress - 0.30) / 0.25))
        idem_loss = proto_loss.new_zeros(())
        if idem_w > 0:
            idem_loss = self.idempotent_loss(rep["h_L2"], ema["h_L2"], visible)
        return dict(proto_loss=proto_loss, idem_loss=idem_loss), aux_weight * proto_loss + idem_w * idem_loss

    def forward_pretrain(self, x, masks=None, tau_s=1., rec_weight=.5, return_graph=True,
                         *, sig_weight=None, progress=0.0):
        b, t, c = x.shape
        p = t // self.patch_len
        if masks is None:
            masks = self.mask_generator(b, p, c, x.device)
        visible, selected = masks["visible"], masks["target"]
        short, long = masks.get("short_horizon", 1), masks.get("long_horizon", 4)
        rep = self.encode(x, visible, tau_s, return_graph, drop_stats=self.v20_mode)
        with torch.no_grad():
            if self.v16_mode:
                ema = self.target_encoder(x, tau_s=tau_s, graphs=False, target_mode=True)
            else:
                target = self.target_latents(self.target_encoder(x, tau_s=tau_s, graphs=False), long)
        pred = self.predict(rep, torch.arange(p, device=x.device), short, long)
        weight = self.sig_weight if sig_weight is None else sig_weight
        if self.v16_mode:
            losses, target = self._v16_losses(rep, ema, pred, visible, selected, progress, weight)
            if self.v17_mode:
                losses.update(self._v17_losses(x, rep, ema, pred, target, selected))
                moe_w, disp_w, soft_inst_w = ((0.01, 0.10, 0.02) if self.v19_mode
                                             else (0.02, 0.15, 0.10))
                losses["loss"] = (losses["loss"] + moe_w * losses["moe_loss"]
                                  + disp_w * losses["disp_loss"] + soft_inst_w * losses["soft_inst_loss"])
            if self.v18_mode:
                phase3_losses, phase3_loss = self._v18_losses(rep, ema, visible, progress)
                losses.update(phase3_losses)
                losses["loss"] = losses["loss"] + phase3_loss
            if self.v20_mode and self.use_koopman_disp:
                disp = self._compute_disp_loss(rep, pred, target, selected)
                losses["disp_loss"] = disp
                losses["loss"] = losses["loss"] + 0.10 * disp
            return losses, self._diagnostics(rep, pred[selected], target[selected])
        sig = None
        if self.projector is not None:
            tokens = rep["z_fast"]
            if self.sigreg_scope == "all":
                tokens = torch.cat((rep["z_slow"], tokens), dim=-1)
            # One channel-patch draw per globally shuffled sequence window.
            index = torch.rand_like(visible.flatten(1), dtype=torch.float32).masked_fill(
                ~visible.flatten(1), -1).argmax(-1)
            samples = tokens.flatten(1, 2)[torch.arange(b, device=x.device), index]
            sig = self.sigreg(self.projector(self.sig_grad_scale(samples)))
        recon, raw_target = None, None
        if self.recon is not None:
            recon = self.recon(pred[selected])
            mean, scale = rep["norm_stats"]
            normalized = (x - mean) / scale
            raw_target = normalized.transpose(1, 2).reshape(b, c, p, self.patch_len)[selected]
        slot_ortho = None
        if self.slot_ortho_weight > 0.0 and self.n_slots > 1:
            slots = F.normalize(rep["S_L3_slots"].float(), dim=-1)  # [B, P, M_s, d_slow]
            gram = slots @ slots.transpose(-1, -2)
            eye = torch.eye(self.n_slots, device=slots.device, dtype=gram.dtype)
            slot_ortho = (gram - eye).square().mean()
        losses = compute_mvp_loss(pred[selected], target[selected], sig, recon, raw_target,
                                  weight, rec_weight,
                                  slot_ortho=slot_ortho, slot_ortho_weight=self.slot_ortho_weight)
        return losses, self._diagnostics(rep, pred[selected], target[selected])

    @staticmethod
    def _diagnostics(rep, pred, target):
        diagnostic = {key: rep[key].detach() if rep[key] is not None else None
                      for key in ("z_slow", "z_fast", "G", "tau_hat", "neighbors")}
        diagnostic.update(prediction=pred.detach(), target=target.detach())
        return diagnostic
