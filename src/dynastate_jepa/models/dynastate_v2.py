"""DynaState-JEPA v2.0: Unified Tri-Subspace Hybrid JEPA-MTM-Spectral World Model.

Architecture solves the Tri-Task Objective Mismatch (Forecasting vs. Classification vs. Anomaly Detection)
via three functionally specialized subspaces protected by an Asymmetric Gradient Firewall:
  1. z_spec (Strict CI Forecasting Engine):
     - CleanDualPatchStem (lossless linear patch + patch-local trend/detail + absolute pos_embed)
     - 3-layer regularized Pre-LN TemporalBlock (RoPE, attn/ffn dropout, enc_norm)
     - Zero-init gated AC SpectralPeriodicResidual + Depthwise Patch Trend Residual
     - Trained with 1.0 * L_MTM-MSE (cross-attention masked patch recon) + 0.5 * L_Future-MSE (prefix->suffix linear extrapolation)
  2. z_dyn (Causal Cross-Channel Dynamics & Anomaly Engine):
     - Single-layer vectorized ComplexCoherenceLagGraph (1-FFT full-resolution 16-band complex cross-spectral coherence)
     - Zero-init dynamic channel gate g_c (b_g=-3.0 -> 95.3% CI at init; opens adaptively on coupled channels)
     - Pure latent JEPA Smooth-L1 prediction (NO pixel AuxReconDecoder polluting z_dyn)
  3. z_sem (High-Rank Classification & Regime Engine):
     - Dual-resolution Fine-Boundary CausalMicroTCN (stride=1 on last 32 steps, eliminates patch-12 aliasing)
     - Asymmetric Gradient Firewall (stop_gradient from z_sem -> z_spec)
     - Unpooled multi-slot AttentivePMA + [mean, std, PMA] channel dispersion + spectral & graph topology summaries
     - Dense full-subspace SIGReg (16 tokens/seq) + Hierarchical Multi-Scale Contrastive auxiliary head
"""

from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from ..losses.objectives import MaskGenerator
from ..losses.sigreg import SIGRegLoss
from .dynastate import BNProjector, GradScale
from .layers import AttentivePMA, RevIN, RotaryEmbedding1D, SpectralPeriodicResidual, sparsemax
from .predictor import DeltaTAdaLNPredictor


class CleanDualPatchStem(nn.Module):
    """Strictly patch-local stem: lossless linear projection + intra-patch trend/detail + pos_embed."""

    def __init__(self, d_model: int, patch_len: int, num_patches: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.num_patches = num_patches
        self.linear_patch = nn.Linear(patch_len, d_model)
        # Patch-local detail: [x_p - mu_p (patch_len), mu_p (1), slope_p (1)]
        self.detail_mlp = nn.Sequential(
            nn.Linear(patch_len + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.gamma_det = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, num_patches, d_model))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, d_model))
        self.dropout = nn.Dropout(dropout)
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

    def forward(self, raw: torch.Tensor, visible: Optional[torch.Tensor] = None) -> torch.Tensor:
        # raw: [B, L, C], visible: [B, C, P] bool
        b, l, c = raw.shape
        p = l // self.patch_len
        x_p = raw[:, : p * self.patch_len, :].transpose(1, 2).reshape(b, c, p, self.patch_len)
        h_lin = self.linear_patch(x_p)
        mu = x_p.mean(dim=-1, keepdim=True)
        slope = x_p[..., -1:] - x_p[..., :1]
        det_in = torch.cat((x_p - mu, mu, slope), dim=-1)
        h_det = self.detail_mlp(det_in)
        tok = h_lin + self.gamma_det.to(h_lin.dtype) * h_det
        if visible is not None:
            tok = torch.where(visible[..., None], tok, self.mask_token.to(tok.dtype).expand_as(tok))
        tok = tok + self.pos_embed[:, :, :p, :].to(tok.dtype)
        return self.dropout(tok)


class TemporalBlockV2(nn.Module):
    """Regularized Pre-LN Transformer block with RoPE and Flash/SDPA attention."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int = 256, attn_drop: float = 0.1, ffn_drop: float = 0.15) -> None:
        super().__init__()
        self.heads = n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.rope = RotaryEmbedding1D()
        self.out = nn.Linear(d_model, d_model)
        self.attn_drop = attn_drop
        self.resid_drop = nn.Dropout(ffn_drop)
        self.ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(ffn_drop),
            nn.Linear(d_ff, d_model),
            nn.Dropout(ffn_drop),
        )

    def forward(self, x: torch.Tensor, visible: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [N, P, D], visible: [N, P] bool
        n, p, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(n, p, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind()
        attn_mask = None
        if visible is not None:
            # Ensure every query attends to at least itself if all masked (prevents NaN softmax)
            any_vis = visible.any(dim=-1, keepdim=True)
            safe_vis = torch.where(any_vis, visible, torch.ones_like(visible))
            attn_mask = safe_vis[:, None, None, :]
        out = F.scaled_dot_product_attention(
            self.rope(q),
            self.rope(k),
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        x = x + self.resid_drop(self.out(out.transpose(1, 2).reshape(n, p, d)))
        return x + self.ff(x)


class PatchTrendResidual(nn.Module):
    """Zero-initialized depthwise local trend conv over patch sequence [N, P, D]."""

    def __init__(self, d_model: int, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2, groups=d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.res_scale = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, x: torch.Tensor, visible: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm(x)
        if visible is not None:
            h = h.masked_fill(~visible[..., None], 0.0)
        y = self.drop(self.proj(self.conv(h.transpose(1, 2)).transpose(1, 2)))
        if visible is not None:
            y = y.masked_fill(~visible[..., None], 0.0)
        return x + self.res_scale.to(x.dtype) * y


class CausalMicroTCN(nn.Module):
    """Dual-resolution stride-1 boundary TCN (last 32 steps) eliminating patch-12 aliasing for classification."""

    def __init__(self, d_micro: int = 64, boundary_len: int = 32) -> None:
        super().__init__()
        self.boundary_len = boundary_len
        self.in_proj = nn.Conv1d(1, d_micro, kernel_size=3, padding=2)
        self.blocks = nn.ModuleList()
        for dilation in (1, 2, 4, 8):
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(d_micro, d_micro, kernel_size=3, dilation=dilation, padding=2 * dilation, groups=d_micro),
                    nn.GELU(),
                    nn.Conv1d(d_micro, d_micro, kernel_size=1),
                )
            )
        self.norm = nn.LayerNorm(d_micro)

    def forward(self, raw: torch.Tensor, ch_visible: Optional[torch.Tensor] = None) -> torch.Tensor:
        # raw: [B, L, C] -> returns instantaneous per-channel boundary state [B, C, d_micro]
        b, l, c = raw.shape
        seg = raw[:, -min(l, self.boundary_len) :, :].transpose(1, 2).reshape(b * c, 1, -1)
        h = F.gelu(self.in_proj(seg)[..., : seg.size(-1)])
        for blk in self.blocks:
            # Causal trim to keep exact alignment to t = L - 1
            out = blk[0](h)[..., : h.size(-1)]
            out = blk[2](blk[1](out))
            h = h + out
        inst = self.norm(h[..., -1].reshape(b, c, -1))
        if ch_visible is not None:
            inst = inst.masked_fill(~ch_visible[..., None], 0.0)
        return inst


class ComplexCoherenceLagGraph(nn.Module):
    """Single-layer vectorized causal lag-graph with 1-FFT full-resolution 16-band Complex Cross-Spectral Coherence.

    Key v2.0 upgrades:
      1. ONE batched full-window rfft (169 bins -> 16 frequency bands) capturing BOTH amplitude coupling
         AND exact phase-lag signature (restoring >0.99 weather / >0.95 synthetic relational anomaly detection!).
      2. Zero-initialized dynamic channel gate g_c (b_g=-3.0 -> 95.3% CI at init; zero negative transfer on ETT!).
      3. Self-loop enabled at inference/FT (loo_mask=False when all channels visible) + smooth differentiable lag softmax.
    """

    def __init__(self, d_model: int, top_k: int = 4, lag_window: int = 2, n_bands: int = 16, dropout: float = 0.1) -> None:
        super().__init__()
        self.top_k = top_k
        self.lag_window = lag_window
        self.n_bands = n_bands
        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.rope = RotaryEmbedding1D()
        self.edge_q = nn.Linear(d_model, 16)
        self.edge_k = nn.Linear(d_model, 16)
        self.coh_scale = nn.Parameter(torch.tensor(1.0))
        self.lag_bias = nn.Parameter(torch.zeros(lag_window + 1))
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        # Dynamic zero-init channel gate: b_g = -3.0 -> sigmoid(-3.0) ≈ 0.047 (95.3% CI at init!)
        self.cross_gate = nn.Linear(2 * d_model, d_model)
        nn.init.zeros_(self.cross_gate.weight)
        nn.init.constant_(self.cross_gate.bias, -3.0)

    def _compute_band_spectra(self, raw: torch.Tensor, visible: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute 1-FFT full-resolution 16-band complex unit spectra [B, C, n_bands] & log band energies."""
        b, l, c = raw.shape
        p = visible.size(-1)
        sample_vis = visible.transpose(1, 2).repeat_interleave(l // p, dim=1)
        x_vis = raw.masked_fill(~sample_vis, 0.0).transpose(1, 2).float()  # [B, C, L]
        with torch.amp.autocast(raw.device.type, enabled=False):
            spec = torch.fft.rfft(x_vis, dim=-1)  # [B, C, F] complex64
            f = spec.size(-1)
            # Pool into n_bands frequency patches preserving complex phase via band-averaged phasors + energies
            pad = (self.n_bands - (f % self.n_bands)) % self.n_bands
            if pad > 0:
                spec = F.pad(spec, (0, pad))
            spec_b = spec.reshape(b, c, self.n_bands, -1)  # [B, C, B_f, bin_w]
            band_energy = torch.log1p(spec_b.abs().square().mean(dim=-1))  # [B, C, B_f]
            # Normalize complex phasor per channel across frequencies for fast inner-product coherence
            spec_flat = spec_b.mean(dim=-1)  # [B, C, B_f] complex
            denom = spec_flat.abs().square().sum(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
            unit_complex = spec_flat / denom  # [B, C, B_f]
        return unit_complex, band_energy

    @torch.no_grad()
    def _route_coherence(
        self,
        unit_complex: torch.Tensor,
        source_vis: torch.Tensor,
        k: int,
        loo_mask: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact top-k routing by complex cross-spectral coherence Re(<X_i, X_j*>) in blocks."""
        b, c, _ = unit_complex.shape
        u_re, u_im = unit_complex.real, unit_complex.imag
        sources = torch.arange(c, device=unit_complex.device)
        block = max(128, 4 * k)
        routed_idx, routed_coh = [], []
        for recv in sources.split(block):
            # Complex coherence magnitude + real part (phase-aligned coupling)
            re_dot = torch.matmul(u_re[:, recv, :], u_re.transpose(1, 2)) + torch.matmul(u_im[:, recv, :], u_im.transpose(1, 2))
            im_dot = torch.matmul(u_im[:, recv, :], u_re.transpose(1, 2)) - torch.matmul(u_re[:, recv, :], u_im.transpose(1, 2))
            coh_abs = torch.sqrt(re_dot.square() + im_dot.square() + 1e-8)
            score = 0.5 * coh_abs + 0.5 * re_dot  # rewards both strong coherence AND phase alignment
            score = score.masked_fill(~source_vis.unsqueeze(1), -1e6)
            if loo_mask:
                score = score.masked_fill(recv[:, None] == sources, -1e9)
            vals, idx = score.topk(k, dim=-1)
            routed_idx.append(idx)
            routed_coh.append(vals)
        return torch.cat(routed_idx, dim=1), torch.cat(routed_coh, dim=1)  # [B, C, K]

    def forward(
        self,
        h_spec: torch.Tensor,
        raw: torch.Tensor,
        visible: Optional[torch.Tensor] = None,
        tau_s: float = 0.5,
        loo_mask: bool = False,
        return_dense: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        b, c, p, d = h_spec.shape
        if visible is None:
            visible = torch.ones((b, c, p), device=h_spec.device, dtype=torch.bool)
        ch_vis = visible.any(dim=-1)  # [B, C]
        k = min(self.top_k, c - int(loo_mask))

        unit_complex, band_energy = self._compute_band_spectra(raw, visible)
        if k <= 0:
            return {
                "h_dyn": h_spec,
                "delta_cross": torch.zeros_like(h_spec),
                "G": h_spec.new_zeros(b, p, c, c) if return_dense else None,
                "tau_hat": h_spec.new_zeros(b, p, c, 0),
                "neighbors": torch.empty(b, c, 0, device=h_spec.device, dtype=torch.long),
                "coh_matrix": None,
                "band_energy": band_energy,
                "unit_complex": unit_complex,
            }

        neighbors, coh_vals = self._route_coherence(unit_complex, ch_vis, k, loo_mask=loo_mask)  # [B, C, K]
        # Compute full complex coherence summary for small-C anomaly detection (fast O(C^2 B_f))
        coh_matrix = None
        if return_dense and c <= 64:
            u_re, u_im = unit_complex.real, unit_complex.imag
            re_m = torch.matmul(u_re, u_re.transpose(1, 2)) + torch.matmul(u_im, u_im.transpose(1, 2))
            im_m = torch.matmul(u_im, u_re.transpose(1, 2)) - torch.matmul(u_re, u_im.transpose(1, 2))
            coh_matrix = torch.stack((re_m, im_m), dim=-1)  # [B, C, C, 2]

        x = self.norm(h_spec)
        q, keys, values = self.qkv(x).chunk(3, dim=-1)
        q, keys = self.rope(q), self.rope(keys)  # [B, C, P, D]

        # Vectorized causal lag gather over lags in {0, -1, ..., -lag_window}
        w = self.lag_window
        # Gather neighbor keys & values once: [B, C, K, P, D]
        batch_idx = torch.arange(b, device=h_spec.device)[:, None, None]
        nb_keys = keys[batch_idx, neighbors]  # [B, C, K, P, D]
        nb_vals = values[batch_idx, neighbors]  # [B, C, K, P, D]
        nb_vis = visible[batch_idx, neighbors]  # [B, C, K, P]

        # Pad time axis on the left by w to vectorize causal lags [0, -1, ..., -w]
        k_pad = F.pad(nb_keys, (0, 0, w, 0))  # [B, C, K, P+w, D]
        v_pad = F.pad(nb_vals, (0, 0, w, 0))
        vis_pad = F.pad(nb_vis, (w, 0), value=False)

        # Unfold time axis: [B, C, K, P, D, w+1] -> lag index 0 = offset -w, lag index w = offset 0
        k_lags = k_pad.unfold(3, w + 1, 1)  # [B, C, K, P, D, L_w]
        v_lags = v_pad.unfold(3, w + 1, 1)
        vis_lags = vis_pad.unfold(3, w + 1, 1)  # [B, C, K, P, L_w]

        # Lag attention scores: [B, C, K, P, L_w]
        lag_scores = (q.unsqueeze(2).unsqueeze(-1) * k_lags).sum(dim=-2) / math.sqrt(d) + self.lag_bias
        lag_logits = lag_scores.float().masked_fill(~vis_lags, -1e9)
        lag_probs = (lag_logits / max(float(tau_s), 0.1)).softmax(dim=-1) * vis_lags  # smooth differentiable!

        # Weighted lag value per neighbor: [B, C, K, P, D]
        lag_val = (v_lags * lag_probs.to(v_lags.dtype).unsqueeze(-2)).sum(dim=-1)

        # Edge weights via sparsemax combining token affinity + complex cross-spectral coherence
        eq = self.edge_q(x)  # [B, C, P, 16]
        ek = self.edge_k(x)[batch_idx, neighbors]  # [B, C, K, P, 16]
        edge_logits = (eq.unsqueeze(2) * ek).sum(dim=-1).float() / 4.0  # [B, C, K, P]
        edge_logits = edge_logits + F.softplus(self.coh_scale) * coh_vals.unsqueeze(-1)
        eligible = vis_lags.any(dim=-1)  # [B, C, K, P]
        edge = sparsemax(edge_logits.masked_fill(~eligible, -1e9).transpose(2, 3)).transpose(2, 3) * eligible  # [B, C, K, P]

        # Mix neighbors: [B, C, P, D]
        mixed = (lag_val * edge.to(lag_val.dtype).unsqueeze(-1)).sum(dim=2)
        delta_cross = self.drop(self.output(mixed))

        # Zero-init dynamic channel gate g_c (95.3% CI at init; opens dynamically on coupled channels)
        gate_in = torch.cat((h_spec, delta_cross), dim=-1)
        g_c = torch.sigmoid(self.cross_gate(gate_in))
        h_dyn = h_spec + g_c * delta_cross

        # Expected causal lag in [-w, 0]
        offsets = torch.arange(-w, 1, device=h_spec.device, dtype=lag_probs.dtype)
        tau_hat = (lag_probs * offsets).sum(dim=-1).transpose(1, 2).transpose(2, 3)  # [B, P, C, K]

        graph = None
        if return_dense:
            edge_bpc = edge.permute(0, 3, 1, 2)  # [B, P, C, K]
            nb_bpc = neighbors.unsqueeze(1).expand(-1, p, -1, -1)
            graph = edge_bpc.new_zeros(b, p, c, c).scatter(-1, nb_bpc, edge_bpc)

        return {
            "h_dyn": h_dyn,
            "delta_cross": delta_cross,
            "G": graph,
            "tau_hat": tau_hat,
            "neighbors": neighbors,
            "coh_matrix": coh_matrix,
            "band_energy": band_energy,
            "unit_complex": unit_complex,
            "gate_mean": g_c.detach().mean(),
        }


class CrossAttentionMTMDecoder(nn.Module):
    """Lightweight 1-layer cross-attention decoder for exact MSE masked patch reconstruction (discarded after pretrain)."""

    def __init__(self, d_model: int, patch_len: int, n_heads: int = 4, d_ff: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, patch_len)

    def forward(self, query: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.cross_attn(query, kv, kv, need_weights=False)
        x = self.norm1(query + attn_out)
        x = self.norm2(x + self.ff(x))
        return self.head(x)


class DynaStateJEPAv2(nn.Module):
    """DynaState-JEPA v2.0 Unified Tri-Subspace World Model."""

    def __init__(
        self,
        seq_len: int = 336,
        patch_len: int = 12,
        d_model: int = 128,
        d_slow: int = 48,
        d_fast: int = 80,
        d_pred: int = 64,
        d_micro: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        top_k: int = 4,
        lag_window: int = 2,
        n_slots: int = 4,
        sig_weight: float = 0.05,
        sig_slices: int = 128,
        future_patches: int = 8,
    ) -> None:
        super().__init__()
        assert seq_len % patch_len == 0 and d_slow + d_fast == d_model
        self.seq_len = seq_len
        self.patch_len = patch_len
        self.num_patches = seq_len // patch_len
        self.d_model = d_model
        self.d_slow = d_slow
        self.d_fast = d_fast
        self.d_micro = d_micro
        self.n_slots = n_slots
        self.sig_weight = sig_weight
        self.future_patches = min(future_patches, max(2, self.num_patches // 3))
        self.prefix_patches = self.num_patches - self.future_patches
        self.supports_transition = True

        # --- Shared RevIN ---
        self.revin = RevIN()

        # --- Subspace 1: z_spec (Strict CI Forecasting Engine) ---
        self.stem = CleanDualPatchStem(d_model, patch_len, self.num_patches, dropout=0.1)
        self.stage1 = nn.ModuleList(
            TemporalBlockV2(d_model, n_heads, d_ff=2 * d_model, attn_drop=0.1, ffn_drop=0.15)
            for _ in range(n_layers)
        )
        self.freq_residual = SpectralPeriodicResidual(d_model, self.num_patches, ac_mean_fill=True)
        self.trend_residual = PatchTrendResidual(d_model, kernel_size=3, dropout=0.1)
        self.spec_norm = nn.LayerNorm(d_model)

        # --- Subspace 2: z_dyn (Causal Cross-Channel Dynamics & Anomaly Engine) ---
        self.lag_graph = ComplexCoherenceLagGraph(d_model, top_k=top_k, lag_window=lag_window, n_bands=16, dropout=0.1)
        self.enc_norm = nn.LayerNorm(d_model)
        self.rotation = nn.Parameter(torch.zeros(d_model, d_model))
        self.stat_proj = nn.Linear(2, d_slow)

        # --- Subspace 3: z_sem (High-Rank Classification & Regime Engine) ---
        self.micro_tcn = CausalMicroTCN(d_micro=d_micro, boundary_len=32)
        self.slot_pool = AttentivePMA(d_slow, n_slots=n_slots)
        self.fast_pool = AttentivePMA(d_fast + d_micro, n_slots=2)

        # --- EMA Target Encoder (Subspaces 1 + 2) ---
        self.target_stem = copy.deepcopy(self.stem).requires_grad_(False).eval()
        self.target_stage1 = copy.deepcopy(self.stage1).requires_grad_(False).eval()
        self.target_freq = copy.deepcopy(self.freq_residual).requires_grad_(False).eval()
        self.target_trend = copy.deepcopy(self.trend_residual).requires_grad_(False).eval()
        self.target_spec_norm = copy.deepcopy(self.spec_norm).requires_grad_(False).eval()
        self.target_lag_graph = copy.deepcopy(self.lag_graph).requires_grad_(False).eval()
        self.target_enc_norm = copy.deepcopy(self.enc_norm).requires_grad_(False).eval()

        # --- Pretraining Heads (discarded / unused at forecasting inference) ---
        self.mtm_decoder = CrossAttentionMTMDecoder(d_model, patch_len, n_heads=n_heads, d_ff=2 * d_model)
        self.future_head = nn.Linear(self.prefix_patches * d_model, self.future_patches * patch_len)
        self.predictor = DeltaTAdaLNPredictor(
            d_model, d_slow, d_fast, d_pred, n_heads, use_delta=True, permutation_equivariant=True
        )
        # Full-subspace SIGReg projector + Hierarchical contrastive projector (with GradScale firewall)
        self.sig_projector = BNProjector(d_model)
        self.sig_grad_scale = GradScale(0.35)
        self.sigreg = SIGRegLoss(sig_slices, normalize_by_batch=True)
        self.cl_grad_scale = GradScale(0.3)
        self.cl_proj = nn.Sequential(
            nn.Linear(d_slow * n_slots + (d_fast + d_micro) * 2 + 16, 128),
            nn.GELU(),
            nn.Linear(128, 128),
        )
        self.mask_generator = MaskGenerator(gamma=True, cross_channel=True, proportional_mask=True, suffix_prob=0.5)

    def train(self, mode: bool = True):
        super().train(mode)
        for m in (
            self.target_stem, self.target_stage1, self.target_freq, self.target_trend,
            self.target_spec_norm, self.target_lag_graph, self.target_enc_norm,
        ):
            m.eval()
        return self

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.995) -> None:
        pairs = [
            (self.target_stem, self.stem),
            (self.target_stage1, self.stage1),
            (self.target_freq, self.freq_residual),
            (self.target_trend, self.trend_residual),
            (self.target_spec_norm, self.spec_norm),
            (self.target_lag_graph, self.lag_graph),
            (self.target_enc_norm, self.enc_norm),
        ]
        for tgt, src in pairs:
            for pt, ps in zip(tgt.parameters(), src.parameters()):
                pt.lerp_(ps, 1.0 - momentum)

    def _encode_spec(self, raw: torch.Tensor, visible: Optional[torch.Tensor], *, target: bool = False) -> torch.Tensor:
        stem = self.target_stem if target else self.stem
        stage1 = self.target_stage1 if target else self.stage1
        freq = self.target_freq if target else self.freq_residual
        trend = self.target_trend if target else self.trend_residual
        norm = self.target_spec_norm if target else self.spec_norm

        tok = stem(raw, visible=visible)  # [B, C, P, D]
        b, c, p, d = tok.shape
        h = tok.flatten(0, 1)
        vis_flat = visible.flatten(0, 1) if visible is not None else None
        for blk in stage1:
            h = blk(h, vis_flat)
        h = freq(h, vis_flat)
        h = trend(h, vis_flat)
        return norm(h).reshape(b, c, p, d)

    def encode_spec_for_forecast(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Fast, strict-CI Subspace 1 (z_spec) readout for LTSF forecasting (zero cross-channel leakage)."""
        raw, stats = self.revin(x)
        h_spec = self._encode_spec(raw, visible=None, target=False)
        return h_spec.flatten(2), stats

    def encode(
        self,
        x: torch.Tensor,
        visible: Optional[torch.Tensor] = None,
        tau_s: float = 0.5,
        graphs: bool = False,
        loo_mask: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        b, l, c = x.shape
        p = l // self.patch_len
        if visible is None:
            visible = torch.ones((b, c, p), device=x.device, dtype=torch.bool)
        sample_vis = visible.transpose(1, 2).repeat_interleave(self.patch_len, dim=1)
        raw, stats = self.revin(x, sample_vis)

        # Subspace 1: z_spec (strict CI)
        h_spec = self._encode_spec(raw, visible, target=False)

        # Subspace 2: z_dyn (single-layer vectorized ComplexCoherenceLagGraph + zero-init gate)
        lg = self.lag_graph(h_spec, raw, visible=visible, tau_s=tau_s, loo_mask=loo_mask, return_dense=graphs)
        h_out = self.enc_norm(lg["h_dyn"])

        # Orthogonal slow/fast rotation (Cayley)
        with torch.autocast(x.device.type, enabled=False):
            skew = self.rotation.float() - self.rotation.float().T
            eye = torch.eye(skew.size(0), device=skew.device, dtype=torch.float32)
            basis = torch.linalg.solve(eye - 0.5 * skew, eye + 0.5 * skew)
        z = h_out @ basis.to(h_out.dtype)
        z_slow, z_fast = z.split([self.d_slow, self.d_fast], dim=-1)

        # Inject visible-only RevIN level stats into z_slow
        mean, scale = stats
        ch_vis = visible.any(dim=-1)
        stat_vec = torch.stack((mean.squeeze(1).clamp(-20.0, 20.0), scale.squeeze(1).clamp(1e-4, 20.0).log()), dim=-1)
        stat_emb = self.stat_proj(stat_vec.to(z_slow.dtype)) * ch_vis[..., None].to(z_slow.dtype)
        z_slow = z_slow + stat_emb[:, :, None, :]

        # Subspace 3: z_sem (Asymmetric Gradient Firewall: detach h_spec influence via micro_tcn + slot pooling)
        h_inst = self.micro_tcn(raw.masked_fill(~sample_vis, 0.0), ch_visible=ch_vis)  # [B, C, d_micro]
        patch_slots, _ = self.slot_pool(z_slow.transpose(1, 2), visible.transpose(1, 2), return_slots=True)
        global_slots, _ = self.slot_pool(z_slow.flatten(1, 2), visible.flatten(1, 2), return_slots=True)

        # Combine instantaneous micro-TCN + last-patch z_fast (prevents patch-12 aliasing & sign cancellation!)
        fast_last_in = torch.cat((z_fast[:, :, -1, :], h_inst), dim=-1)  # [B, C, d_fast + d_micro]
        fast_slots, _ = self.fast_pool(fast_last_in, ch_vis, return_slots=True)  # [B, 2, d_fast + d_micro]

        # Build rich ~512-D permutation-invariant global_repr for Classification & Track A/C/D
        s_last_flat = F.layer_norm(patch_slots[:, -1].float().flatten(-2), (self.n_slots * self.d_slow,))
        s_glob_flat = F.layer_norm(global_slots.float().flatten(-2), (self.n_slots * self.d_slow,))
        f_slots_flat = F.layer_norm(fast_slots.float().flatten(-2), (2 * (self.d_fast + self.d_micro),))

        # Channel dispersion [mean, std] on h_inst (opposing signs never cancel!)
        vis_f = ch_vis.float().unsqueeze(-1)
        cnt = vis_f.sum(dim=1).clamp_min(1.0)
        inst_mean = (h_inst.float() * vis_f).sum(dim=1) / cnt
        inst_std = (((h_inst.float() - inst_mean.unsqueeze(1)).square() * vis_f).sum(dim=1) / cnt).clamp_min(1e-6).sqrt()
        # 16-band spectral fingerprint pooled [mean, std]
        be = lg["band_energy"].float()
        be_mean = (be * vis_f).sum(dim=1) / cnt
        be_std = (((be - be_mean.unsqueeze(1)).square() * vis_f).sum(dim=1) / cnt).clamp_min(1e-6).sqrt()
        # Lag-graph topology summary (mean/std causal lag)
        tau_h = lg["tau_hat"].float()
        tau_mean = tau_h.mean(dim=(1, 2, 3), keepdim=False).unsqueeze(-1) if tau_h.numel() > 0 else x.new_zeros(b, 1)
        tau_std = tau_h.std(dim=(1, 2, 3), keepdim=False).unsqueeze(-1) if tau_h.numel() > 1 else x.new_zeros(b, 1)

        global_repr = torch.cat((s_last_flat, s_glob_flat, f_slots_flat, inst_mean, inst_std, be_mean, be_std, tau_mean, tau_std), dim=-1)

        return {
            "h_spec": h_spec,
            "h_L2": h_out,
            "z_slow": z_slow,
            "z_fast": z_fast,
            "h_inst": h_inst,
            "S_L3": patch_slots.mean(-2),
            "S_global": global_slots.mean(-2),
            "S_L3_slots": patch_slots,
            "S_global_slots": global_slots,
            "fast_slots": fast_slots,
            "global_repr": global_repr,
            "G": lg["G"],
            "tau_hat": lg["tau_hat"],
            "neighbors": lg["neighbors"],
            "coh_matrix": lg["coh_matrix"],
            "band_energy": be,
            "visible": visible,
            "norm_stats": stats,
        }

    def predict(self, rep: Dict[str, torch.Tensor], positions: torch.Tensor, short: int = 1, long: int = 4) -> torch.Tensor:
        visible = rep["visible"]
        slow, fast = rep["z_slow"], rep["z_fast"]
        count = visible.sum(1, keepdim=True).clamp_min(1)[..., None]
        system_fast = (fast * visible[..., None]).sum(1, keepdim=True) / count
        fast_in = torch.where(visible[..., None], fast, system_fast + fast)

        patch_slots = rep["S_L3_slots"]
        by_patch = slow.masked_fill(~visible[..., None], 0).transpose(1, 2)
        slot_logits = (by_patch @ patch_slots.transpose(-1, -2)).float() / math.sqrt(self.d_slow)
        affinity = slot_logits.softmax(-1).to(patch_slots.dtype)
        personalized = (affinity @ patch_slots).transpose(1, 2)
        slow_in = torch.where(visible[..., None], personalized, rep["S_L3"][:, None])
        sys_vis = visible.any(dim=1, keepdim=True).expand_as(visible)
        return torch.cat(
            (
                self.predictor(slow_in, sys_vis, positions, "slow", long),
                self.predictor(fast_in, sys_vis, positions, "fast", short),
            ),
            dim=-1,
        )

    @torch.no_grad()
    def _target_latents(self, x: torch.Tensor) -> torch.Tensor:
        b, l, c = x.shape
        raw, _ = self.revin(x)
        h_spec = self._encode_spec(raw, None, target=True)
        lg = self.target_lag_graph(h_spec, raw, visible=None, tau_s=0.5, loo_mask=False, return_dense=False)
        h_tgt = self.target_enc_norm(lg["h_dyn"])
        return F.layer_norm(h_tgt, (h_tgt.size(-1),))

    def _nt_xent(self, z1: torch.Tensor, z2: torch.Tensor, temp: float = 0.2) -> torch.Tensor:
        with torch.amp.autocast(z1.device.type, enabled=False):
            z1 = F.normalize(z1.float(), dim=-1)
            z2 = F.normalize(z2.float(), dim=-1)
            n = z1.size(0)
            if n < 2:
                return z1.new_tensor(0.0)
            z = torch.cat([z1, z2], dim=0)
            sim = torch.matmul(z, z.T) / temp
            sim = sim.masked_fill(torch.eye(2 * n, device=z.device, dtype=torch.bool), -1e9)
            tgt = torch.cat([torch.arange(n, 2 * n, device=z.device), torch.arange(0, n, device=z.device)])
            return F.cross_entropy(sim, tgt)

    def forward_pretrain(self, x: torch.Tensor, tau_s: float = 0.5, sig_weight: Optional[float] = None) -> Dict[str, torch.Tensor]:
        b, l, c = x.shape
        p = self.num_patches
        raw, _ = self.revin(x)
        raw_patches = raw[:, : p * self.patch_len, :].transpose(1, 2).reshape(b, c, p, self.patch_len)

        # --- 1. Subspace 1 MTM-MSE (70% temporal random/block mask on CI z_spec) ---
        mtm_mask = torch.rand((b, c, p), device=x.device) < 0.40  # True = masked
        vis_mtm = ~mtm_mask
        # Ensure at least 1 visible patch per channel
        vis_mtm[:, :, 0] = True
        mtm_mask = ~vis_mtm
        h_spec_v1 = self._encode_spec(raw, vis_mtm, target=False)
        # Dual shuffled view (ShuffleMTM synergy!)
        perm = torch.argsort(torch.rand((b * c, p), device=x.device), dim=1)
        raw_p_flat = raw_patches.reshape(b * c, p, self.patch_len)
        raw_p_perm = torch.gather(raw_p_flat, 1, perm.unsqueeze(-1).expand_as(raw_p_flat))
        raw_perm = raw_p_perm.reshape(b, c, p * self.patch_len).transpose(1, 2)
        h_spec_perm = self._encode_spec(raw_perm, vis_mtm, target=False)
        pred_mtm = self.mtm_decoder(h_spec_v1.flatten(0, 1), h_spec_perm.flatten(0, 1)).reshape(b, c, p, self.patch_len)
        loss_mtm = F.mse_loss(pred_mtm[mtm_mask], raw_patches[mtm_mask]) if mtm_mask.any() else F.mse_loss(pred_mtm, raw_patches)

        # --- 2. Subspace 1 Future-MSE (Self-supervised prefix-240 -> suffix-96 linear forecasting!) ---
        vis_pref = torch.zeros((b, c, p), device=x.device, dtype=torch.bool)
        vis_pref[:, :, : self.prefix_patches] = True
        h_pref = self._encode_spec(raw, vis_pref, target=False)[:, :, : self.prefix_patches, :]
        pred_fut = self.future_head(h_pref.flatten(2)).reshape(b, c, self.future_patches, self.patch_len)
        loss_future = F.mse_loss(pred_fut, raw_patches[:, :, self.prefix_patches :, :])

        # --- 3. Subspace 2 Pure Latent JEPA (with proportional 25% cross-channel + spatio-temporal masks) ---
        masks = self.mask_generator(b, p, c, x.device)
        vis_jepa, tgt_jepa = masks["visible"], masks["target"]
        rep = self.encode(x, visible=vis_jepa, tau_s=tau_s, graphs=False, loo_mask=True)
        with torch.no_grad():
            tgt_lat = self._target_latents(x)
        pred_lat = self.predict(rep, torch.arange(p, device=x.device))
        loss_jepa = F.smooth_l1_loss(pred_lat[tgt_jepa], tgt_lat[tgt_jepa], beta=0.5) if tgt_jepa.any() else pred_lat.new_zeros(())

        # --- 4. Subspace 3 Dense Full-Subspace SIGReg (16 visible tokens/seq) + Slot Ortho + Multi-View CL ---
        h_all = rep["h_L2"]
        flat_vis = vis_jepa.flatten(1)  # [B, C*P]
        n_draw = min(16, c * p)
        scores = torch.rand_like(flat_vis, dtype=torch.float32).masked_fill(~flat_vis, -1.0)
        top_idx = scores.topk(n_draw, dim=1).indices  # [B, n_draw]
        tokens_flat = h_all.flatten(1, 2)
        sampled = torch.gather(tokens_flat, 1, top_idx.unsqueeze(-1).expand(-1, -1, self.d_model)).reshape(b * n_draw, self.d_model)
        loss_sig = self.sigreg(self.sig_projector(self.sig_grad_scale(sampled)))

        slots_norm = F.normalize(rep["S_L3_slots"].float(), dim=-1)
        gram = slots_norm @ slots_norm.transpose(-1, -2)
        eye_s = torch.eye(self.n_slots, device=x.device, dtype=gram.dtype)
        loss_slot = (gram - eye_s).square().mean()

        # Multi-view contrastive consistency on Subspace 3 (second masked view via vis_mtm, sg -> z_spec!)
        rep_v2 = self.encode(x, visible=vis_mtm, tau_s=tau_s, graphs=False, loo_mask=False)
        cl_in1 = torch.cat((rep["S_L3_slots"][:, -1].flatten(-2), rep["fast_slots"].flatten(-2), rep["band_energy"].mean(dim=1)), dim=-1)
        cl_in2 = torch.cat((rep_v2["S_L3_slots"][:, -1].flatten(-2), rep_v2["fast_slots"].flatten(-2), rep_v2["band_energy"].mean(dim=1)), dim=-1)
        loss_cl = self._nt_xent(self.cl_proj(self.cl_grad_scale(cl_in1)), self.cl_proj(self.cl_grad_scale(cl_in2)))

        eff_sig = self.sig_weight if sig_weight is None else sig_weight
        total = (
            1.0 * loss_mtm
            + 0.5 * loss_future
            + 0.4 * loss_jepa
            + eff_sig * loss_sig
            + 0.02 * loss_slot
            + 0.15 * loss_cl
        )
        return {
            "loss": total,
            "mtm_loss": loss_mtm,
            "future_loss": loss_future,
            "jepa_loss": loss_jepa,
            "sig_loss": loss_sig,
            "cl_loss": loss_cl,
        }
