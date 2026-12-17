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
from .layers import (AttentivePMA, LegacyAttentivePMA, MovingAvgDecomp,
                     MultiScaleDilatedTCN, RevIN, SpectralPeriodicResidual,
                     TemporalBlock)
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
                 use_freq_residual: bool = False, v15_mode: bool = False):
        super().__init__()
        if not isinstance(n_slots, int) or n_slots < 1:
            raise ValueError("n_slots must be a positive integer")
        if legacy_pma and n_slots != 1:
            raise ValueError("The legacy PMA exports one state slot")
        self.patch_len, self.d_slow = patch_len, d_slow
        self.use_freq_residual = use_freq_residual or v15_mode
        self.v15_mode = v15_mode
        self.revin, self.decomp = RevIN(), MovingAvgDecomp()
        self.tokenizer = MultiScaleDilatedTCN(d_model, patch_len)
        self.raw_patch_proj = nn.Linear(patch_len, d_model) if self.use_freq_residual else None
        self.raw_patch_norm = nn.LayerNorm(d_model) if v15_mode else None
        self.raw_patch_gate = (
            nn.Parameter(torch.full((1, 1, 1, d_model), 0.05)) if v15_mode else None
        )
        self.stage1 = nn.ModuleList(TemporalBlock(d_model, n_heads) for _ in range(2))
        self.freq_residual = (
            SpectralPeriodicResidual(d_model, seq_len // patch_len, ac_mean_fill=v15_mode)
            if self.use_freq_residual else None
        )
        self.stage2 = nn.ModuleList(
            SparseLagGraphAttention(d_model, seq_len, top_k, lag_window, use_loo_mask,
                                    causal_lag=causal_lag, use_innovation=use_innovation,
                                    fast_spectra=v15_mode, patch_len=patch_len)
            for _ in range(2)) if use_lag_graph else nn.ModuleList()
        self.cross_mix_gate = (
            nn.Parameter(torch.full((1, 1, 1, d_model), 1.0 if v15_mode else 0.0))
            if self.use_freq_residual else None
        )
        # A learned square orthogonal rotation partitions complementary subspaces.
        self.rotation = nn.Parameter(torch.zeros(d_model, d_model))
        self.stat_proj = nn.Linear(2, d_slow)
        self.pool = LegacyAttentivePMA(d_slow) if legacy_pma else AttentivePMA(d_slow, n_slots)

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
        return tok

    def forward(self, x, visible=None, tau_s=.1, graphs=True, component=None):
        b, t, c = x.shape
        p = t // self.patch_len
        if visible is None:
            visible = torch.ones((b, c, p), device=x.device, dtype=torch.bool)
        sample_visible = visible.transpose(1, 2).repeat_interleave(self.patch_len, dim=1)
        raw, stats = self.revin(x, sample_visible)
        tokens = self.stem(raw, component)
        tokens = tokens.masked_fill(~visible[..., None], 0)
        h = tokens.flatten(0, 1)
        vis_flat = visible.flatten(0, 1)
        for block in self.stage1:
            h = block(h, vis_flat)
        if self.freq_residual is not None:
            h = self.freq_residual(h, vis_flat)
        h1 = h.reshape_as(tokens)
        h2, graph, lags, neighbors = h1, None, None, None
        for layer in self.stage2:
            # Whole-window RevIN statistics would expose future raw samples to prefix routing.
            routing_raw = x if layer.use_innovation else raw
            # Keep recomputable shifted banks out of the training activation budget.
            if self.training and torch.is_grad_enabled():
                h2, graph, lags, neighbors = checkpoint(
                    layer, h2, routing_raw, visible, tau_s, graphs, use_reentrant=False)
            else:
                h2, graph, lags, neighbors = layer(h2, routing_raw, visible, tau_s, graphs)
        if self.cross_mix_gate is not None and len(self.stage2):
            alpha = torch.sigmoid(self.cross_mix_gate).to(h2.dtype)
            h2 = h1 + alpha * (h2 - h1)
        with torch.autocast(x.device.type, enabled=False):
            skew = self.rotation.float() - self.rotation.float().T
            if self.v15_mode:
                # Fast exact Cayley orthogonalization: Q = (I - 0.5*A)^{-1} (I + 0.5*A)
                eye = torch.eye(skew.size(0), device=skew.device, dtype=torch.float32)
                basis = torch.linalg.solve(eye - 0.5 * skew, eye + 0.5 * skew)
            else:
                basis = torch.matrix_exp(skew)
        z = h2 @ basis.to(h2.dtype)
        slow, fast = z.split([self.d_slow, z.size(-1) - self.d_slow], dim=-1)
        mean, scale = stats
        ch_visible = visible.any(dim=-1)
        stat_vec = torch.stack((mean.squeeze(1).clamp(-20., 20.),
                                scale.squeeze(1).clamp(1e-4, 20.).log()), dim=-1)
        stat_emb = self.stat_proj(stat_vec.to(slow.dtype)) * ch_visible[..., None].to(slow.dtype)
        slow = slow + stat_emb[:, :, None, :]
        by_time = slow.transpose(1, 2)
        patch_slots, patch_slot_attn = self.pool(by_time, visible.transpose(1, 2), return_slots=True)
        global_slots, _ = self.pool(slow.flatten(1, 2), visible.flatten(1, 2), return_slots=True)
        return dict(h_L1=h1, h_L2=h2, z_slow=slow, z_fast=fast, S_L3=patch_slots.mean(-2),
                    S_global=global_slots.mean(-2), S_L3_slots=patch_slots,
                    S_global_slots=global_slots, slot_attn=patch_slot_attn,
                    G=graph, tau_hat=lags, neighbors=neighbors,
                    visible=visible, norm_stats=stats)


class DynaStateJEPA(nn.Module):
    def __init__(self, seq_len=128, patch_len=8, d_model=128, d_slow=48, d_fast=80,
                 d_pred=64, n_heads=4, top_k=4, lag_window=3, use_lag_graph=True,
                 use_subspace_binding=True, sigreg_scope="fast_only", use_recon=True,
                 use_loo_mask=True, sig_weight=.05, sig_slices=32, use_delta=True,
                 cross_channel_masks=True, causal_lag: bool = True,
                 sig_grad_scale: float = .25, normalize_by_batch: bool = True,
                 use_innovation: bool = True, n_slots: int = 1, *, legacy_pma: bool = False,
                 use_freq_residual: bool = False, v15_mode: bool = False,
                 slot_ortho_weight: float = 0.0):
        super().__init__()
        if (min(seq_len, patch_len, d_model, d_pred, n_heads, d_slow, d_fast, top_k) < 1
                or seq_len % patch_len or seq_len // patch_len < 2 or lag_window < 0
                or d_slow + d_fast != d_model or d_model % (2 * n_heads)
                or d_pred % n_heads or sigreg_scope not in {"fast_only", "all", "none"}):
            raise ValueError("Incompatible model dimensions or SIGReg scope")
        self.seq_len, self.patch_len = seq_len, patch_len
        self.d_model, self.d_slow, self.d_fast = d_model, d_slow, d_fast
        self.n_slots, self.legacy_pma = n_slots, legacy_pma
        self.use_freq_residual = use_freq_residual or v15_mode
        self.v15_mode = v15_mode
        self.slot_ortho_weight = slot_ortho_weight if slot_ortho_weight > 0 else (0.02 if v15_mode else 0.0)
        self.supports_transition = True
        self.channel_independent = False
        self.use_subspace_binding, self.sigreg_scope = use_subspace_binding, sigreg_scope
        self.sig_weight = sig_weight
        self.encoder = Encoder(seq_len, patch_len, d_model, d_slow, n_heads, top_k,
                               lag_window, use_lag_graph, use_loo_mask, causal_lag=causal_lag,
                               use_innovation=use_innovation, n_slots=n_slots, legacy_pma=legacy_pma,
                               use_freq_residual=self.use_freq_residual, v15_mode=v15_mode)
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False).eval()
        self.predictor = DeltaTAdaLNPredictor(d_model, d_slow, d_fast, d_pred, n_heads, use_delta,
                                              permutation_equivariant=v15_mode)
        self.projector = (BNProjector(d_fast if sigreg_scope == "fast_only" else d_model)
                          if sigreg_scope != "none" else None)
        self.sig_grad_scale = GradScale(sig_grad_scale)
        self.sigreg = SIGRegLoss(sig_slices, normalize_by_batch=normalize_by_batch)
        self.recon = AuxReconDecoder(d_model, patch_len) if use_recon else None
        self.mask_generator = MaskGenerator(gamma=use_loo_mask, cross_channel=cross_channel_masks,
                                            proportional_mask=v15_mode,
                                            suffix_prob=0.5 if v15_mode else 0.0)

    def train(self, mode=True):
        super().train(mode)
        self.target_encoder.eval()
        return self

    @torch.no_grad()
    def update_ema(self, momentum=.996):
        for target, online in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            target.lerp_(online, 1 - momentum)

    def encode(self, x, visible=None, tau_s=.1, graphs=True):
        if x.ndim != 3 or x.size(1) != self.seq_len:
            raise ValueError(f"Expected [batch, {self.seq_len}, channels]")
        return self.encoder(x, visible, tau_s, graphs)

    def predict(self, rep, positions, short=1, long=4, delta_override=None):
        visible = rep["visible"]
        slow, fast = rep["z_slow"], rep["z_fast"]
        if self.channel_independent:
            return self.predictor(rep["h_L2"], visible, positions, "all", short, delta_override)
        if not self.use_subspace_binding:
            h = rep["h_L2"]
            count = visible.sum(1, keepdim=True).clamp_min(1)[..., None]
            state = (h * visible[..., None]).sum(1, keepdim=True) / count
            tokens = torch.where(visible[..., None], h + state, state)
            system_visible = visible.any(dim=1, keepdim=True).expand_as(visible)
            return self.predictor(tokens, system_visible, positions, "all", short, delta_override)
        # Give hidden receivers access to the fast states of visible channels.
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

    def forward_pretrain(self, x, masks=None, tau_s=1., rec_weight=.5, return_graph=True,
                         *, sig_weight=None):
        b, t, c = x.shape
        p = t // self.patch_len
        if masks is None:
            masks = self.mask_generator(b, p, c, x.device)
        visible, selected = masks["visible"], masks["target"]
        short, long = masks.get("short_horizon", 1), masks.get("long_horizon", 4)
        rep = self.encode(x, visible, tau_s, return_graph)
        with torch.no_grad():
            target = self.target_latents(self.target_encoder(x, tau_s=tau_s, graphs=False), long)
        pred = self.predict(rep, torch.arange(p, device=x.device), short, long)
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
        weight = self.sig_weight if sig_weight is None else sig_weight
        losses = compute_mvp_loss(pred[selected], target[selected], sig, recon, raw_target,
                                  weight, rec_weight,
                                  slot_ortho=slot_ortho, slot_ortho_weight=self.slot_ortho_weight)
        diagnostic = {key: rep[key].detach() if rep[key] is not None else None
                      for key in ("z_slow", "z_fast", "G", "tau_hat", "neighbors")}
        diagnostic.update(prediction=pred[selected].detach(), target=target[selected].detach())
        return losses, diagnostic
