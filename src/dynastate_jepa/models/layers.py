"""Time-series and Transformer building blocks."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class RevIN(nn.Module):
    def __init__(self, eps=1e-5, scale_floor=0.0, gate_tau=0.0, flat_floor=0.5):
        super().__init__()
        self.eps = eps
        self.scale_floor = float(scale_floor)
        self.gate_tau = float(gate_tau)
        self.flat_floor = float(flat_floor)

    def forward(self, x, visible=None):
        if visible is None:
            visible = torch.ones_like(x, dtype=torch.bool)
        count = visible.sum(1, keepdim=True).clamp_min(1)
        mean = x.masked_fill(~visible, 0).sum(1, keepdim=True) / count
        variance = (x - mean).masked_fill(~visible, 0).square().sum(1, keepdim=True) / count
        if self.gate_tau > 0.0:
            # 4th-order Butterworth variance gate (DynaState v2.2):
            # preserves absolute DC level on flat/binary/quasi-stationary channels (g -> 0)
            # while maintaining full shift-invariant RevIN on continuous dynamic series (g -> 1).
            var2 = variance.square()
            tau4 = self.gate_tau ** 4
            gate = var2 / (var2 + tau4)
            eff_mean = gate * mean
            eff_eps = (
                self.eps
                + self.scale_floor * self.scale_floor
                + (1.0 - gate) * (self.flat_floor * self.flat_floor)
            )
            scale = torch.where(visible.any(1, keepdim=True), (variance + eff_eps).sqrt(), 1.)
            eff_mean, scale = eff_mean.detach(), scale.detach()
            return ((x - eff_mean) / scale).masked_fill(~visible, 0), (eff_mean, scale)
        eff_eps = self.eps + self.scale_floor * self.scale_floor
        scale = torch.where(visible.any(1, keepdim=True), (variance + eff_eps).sqrt(), 1.)
        mean, scale = mean.detach(), scale.detach()
        return ((x - mean) / scale).masked_fill(~visible, 0), (mean, scale)

    @staticmethod
    def inverse(x, stats):
        mean, scale = stats
        return x * scale + mean


class MovingAvgDecomp(nn.Module):
    def __init__(self, kernel=9):
        super().__init__()
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("Moving average needs an odd positive kernel")
        self.kernel = kernel

    def forward(self, x):
        pad = self.kernel // 2
        trend = F.avg_pool1d(F.pad(x, (pad, pad), mode="replicate"), self.kernel, stride=1)
        return trend, x - trend


def sinusoidal(values, width):
    frequencies = torch.exp(-torch.arange(0, width, 2, device=values.device).float()
                            * (math.log(10000.) / width))
    phase = values.float().unsqueeze(-1) * frequencies
    return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)[..., :width]


class RotaryEmbedding1D(nn.Module):
    def forward(self, x):
        phase = sinusoidal(torch.arange(x.size(-2), device=x.device), x.size(-1))
        sin, cos = phase[..., ::2].to(x.dtype), phase[..., 1::2].to(x.dtype)
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class MultiScaleDilatedTCN(nn.Module):
    def __init__(self, d_model, patch_len):
        super().__init__()
        width = max(8, d_model // 8)
        self.branches = nn.ModuleList(nn.Conv1d(2, width, k, dilation=d,
                                                padding=d * (k // 2))
                                      for k, d in ((3, 1), (5, 2), (3, 4)))
        self.patch = nn.Conv1d(3 * width, d_model, patch_len, stride=patch_len)

    def forward(self, trend, seasonal):
        x = torch.stack((trend, seasonal), dim=1)
        return self.patch(torch.cat([F.gelu(conv(x)) for conv in self.branches], dim=1)).transpose(1, 2)


class CausalMicroTCN(nn.Module):
    """Preserve local detail with causal convolutions before patch projection."""

    def __init__(self, d_model, patch_len):
        super().__init__()
        width = max(8, d_model // 8)
        self.branches = nn.ModuleList(nn.Conv1d(1, width, 3, dilation=d) for d in (1, 2, 4))
        self.patch = nn.Conv1d(3 * width, d_model, patch_len, stride=patch_len)

    def causal_features(self, x):
        features = [conv(F.pad(x, ((conv.kernel_size[0] - 1) * conv.dilation[0], 0)))
                    for conv in self.branches]
        return F.gelu(torch.cat(features, dim=1))

    def forward(self, x):
        return self.patch(self.causal_features(x)).transpose(1, 2)


class SpectralPeriodicResidual(nn.Module):
    """Lightweight per-channel multi-scale frequency/periodic residual block (DynaState v1.4).

    Operates strictly per-channel on visible-masked patch tokens [N, P, D]:
      1. FP32 rfft along patch time axis P -> F = P // 2 + 1 frequency bins
      2. Learnable complex spectral filter + amplitude-conditioned harmonic gate
      3. Inverse rfft -> LayerNorm -> zero-initialized residual scale for stable integration
    Zero cross-channel leakage and O(N * P log P) cost.
    """

    def __init__(self, d_model: int, num_patches: int, *, ac_mean_fill: bool = False):
        super().__init__()
        self.num_patches = num_patches
        self.num_freqs = num_patches // 2 + 1
        self.ac_mean_fill = ac_mean_fill
        self.norm_in = nn.LayerNorm(d_model)
        # Complex multiplicative spectral weights per (freq_bin, feature_dim)
        self.weight_re = nn.Parameter(torch.ones(1, self.num_freqs, d_model) * 0.5)
        self.weight_im = nn.Parameter(torch.zeros(1, self.num_freqs, d_model))
        # Lightweight harmonic gate conditioned on log-magnitude spectrum
        self.freq_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
            nn.Sigmoid(),
        )
        self.proj = nn.Linear(d_model, d_model)
        self.norm_out = nn.LayerNorm(d_model)
        # Zero-init residual scale so v1.4/v1.5 starts smoothly from v1.3 dynamics
        self.res_scale = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, x: torch.Tensor, visible: torch.Tensor | None = None) -> torch.Tensor:
        # x: [N, P, D], visible: [N, P] bool
        orig_dtype = x.dtype
        h = self.norm_in(x)
        if visible is not None:
            if self.ac_mean_fill:
                # Mean-fill masked holes & remove DC before rfft to eliminate sinc ringing.
                vis_f = visible[..., None].to(h.dtype)
                vis_mean = (h * vis_f).sum(dim=1, keepdim=True) / vis_f.sum(dim=1, keepdim=True).clamp_min(1.0)
                h = torch.where(visible[..., None], h - vis_mean, torch.zeros_like(h))
            else:
                h = h.masked_fill(~visible[..., None], 0.0)
        elif self.ac_mean_fill:
            h = h - h.mean(dim=1, keepdim=True)
        p = h.size(1)
        with torch.amp.autocast(x.device.type, enabled=False):
            spec = torch.fft.rfft(h.float(), dim=1)  # [N, F, D] complex64
            f = spec.size(1)
            w_re = self.weight_re[:, :f, :].float()
            w_im = self.weight_im[:, :f, :].float()
            # Complex multiplication: (a + bi)(c + di) = (ac - bd) + (ad + bc)i
            real = spec.real * w_re - spec.imag * w_im
            imag = spec.real * w_im + spec.imag * w_re
            mag = torch.log1p(spec.abs())
            gate = self.freq_gate(mag)
            filtered = torch.complex(real * gate, imag * gate)
            out = torch.fft.irfft(filtered, n=p, dim=1)
        out = self.norm_out(self.proj(out.to(orig_dtype)))
        if visible is not None:
            out = out.masked_fill(~visible[..., None], 0.0)
        return x + self.res_scale.to(orig_dtype) * out


class AdaLNZero(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.modulation = nn.Linear(width, 3 * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition):
        shift, scale, gate = self.modulation(condition).chunk(3, dim=-1)
        return self.norm(x) * (1 + scale) + shift, gate


def sparsemax(logits):
    """Finite logits in, exact zeros out."""
    shifted = logits - logits.amax(-1, keepdim=True)
    sorted_logits = shifted.sort(dim=-1, descending=True).values
    ranks = torch.arange(1, logits.size(-1) + 1, device=logits.device)
    cumulative = sorted_logits.cumsum(-1) - 1
    support = (sorted_logits * ranks > cumulative).sum(-1, keepdim=True).clamp_min(1)
    threshold = cumulative.gather(-1, support - 1) / support
    return (shifted - threshold).clamp_min(0)


class TemporalBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.rope = RotaryEmbedding1D()
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, x, visible):
        b, p, d = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, p, 3, self.heads, d // self.heads).permute(
            2, 0, 3, 1, 4).unbind()
        output = F.scaled_dot_product_attention(self.rope(q), self.rope(k), v,
                                                attn_mask=visible[:, None, None, :])
        x = x + self.out(output.transpose(1, 2).reshape(b, p, d))
        return x + self.ff(x)


class AttentivePMA(nn.Module):
    """Pool tokens into independent subsystem slots with shared projections."""

    def __init__(self, width, n_slots=1):
        super().__init__()
        if not isinstance(n_slots, int) or n_slots < 1:
            raise ValueError("n_slots must be a positive integer")
        self.n_slots = n_slots
        query = (torch.randn(1, width) * .02 if n_slots == 1
                 else nn.init.orthogonal_(torch.empty(n_slots, width)))
        self.query = nn.Parameter(query)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.readout = nn.Linear(width, width)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        key = prefix + "query"
        query = state_dict.get(key)
        if self.n_slots == 1 and query is not None and query.shape == self.query.shape[1:]:
            state_dict[key] = query.unsqueeze(0)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def forward(self, x, mask=None, return_slots=False):
        if mask is not None:
            x = x.masked_fill(~mask[..., None], 0)
        if self.n_slots > 1:
            # Competitive slot assignment across slots (Locatello et al.): prevents
            # all M_s slots from collapsing to the same uniform channel average.
            keys = F.normalize(self.key(x).float(), dim=-1)
            queries = F.normalize(self.query.float(), dim=-1)
            logits = (keys @ queries.T).transpose(-1, -2) * 4.0
            if mask is not None:
                keep = mask.unsqueeze(-2)
                attn = logits.softmax(dim=-2).masked_fill(~keep, 0)
            else:
                attn = logits.softmax(dim=-2)
            weights = attn / attn.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            logits = (self.key(x) @ self.query.T).transpose(-1, -2).float() / math.sqrt(x.size(-1))
            if mask is not None:
                keep = mask.unsqueeze(-2)
                logits = logits.masked_fill(~keep, torch.finfo(logits.dtype).min)
            weights = logits.softmax(dim=-1)
            if mask is not None:
                weights = weights.masked_fill(~keep, 0)
        values = self.value(x)
        slots = self.readout(weights.to(values.dtype) @ values)
        if mask is not None:
            slots = slots.masked_fill(~mask.any(dim=-1, keepdim=True).unsqueeze(-1), 0)
        if return_slots:
            return slots, weights
        return slots.squeeze(-2) if self.n_slots == 1 else slots.mean(-2)


class LegacyAttentivePMA(nn.Module):
    """Preserve the v1.1/v1.2 joint readout and checkpoint parameters."""

    def __init__(self, width, queries=4):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(queries, width) * .1)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.readout = nn.Linear(queries * width, width)

    def forward(self, x, visible, return_slots=False):
        logits = self.key(x) @ self.queries.T / x.size(-1)**.5
        weights = logits.float().masked_fill(~visible[..., None], -1e9).softmax(dim=-2)
        pooled = (weights.to(x.dtype) * visible[..., None]).transpose(-1, -2) @ self.value(x)
        state = self.readout(pooled.flatten(-2))
        if return_slots:
            return state.unsqueeze(-2), (weights * visible[..., None]).mean(-1).unsqueeze(-2)
        return state


class MultiScaledScalarEncoder(nn.Module):
    """Embed a scalar with a smooth mixture of nine logarithmic scales."""

    def __init__(self, d_stat: int = 16):
        super().__init__()
        self.register_buffer("scales", 10.0 ** torch.arange(-4, 5))
        self.eps = 1.1
        self.weight = nn.Parameter(torch.randn(9, d_stat))
        self.bias = nn.Parameter(torch.randn(9, d_stat))

    def forward(self, s):
        s = s.float().unsqueeze(-2)
        scales = self.scales.float()[:, None]
        # Interpolate on log magnitude and normalize each scale independently.
        log_mag = s.abs().clamp_min(1e-4).log10()
        mix = (-(log_mag - scales.log10()).square() / self.eps).softmax(dim=-2)
        values = s * self.weight.float() + scales * self.bias.float()
        return (mix * F.layer_norm(values, (values.size(-1),))).sum(dim=-2)


class MaskedSTARCore(nn.Module):
    """Pool visible channels per patch and redistribute the shared core."""

    def __init__(self, d_model: int, d_core: int = 64, deterministic_train: bool = False):
        super().__init__()
        self.deterministic_train = deterministic_train
        self.mlp1 = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_core))
        self.mlp2 = nn.Sequential(nn.Linear(d_model + d_core, d_model), nn.GELU(),
                                  nn.Linear(d_model, d_model))
        self.core_proj = nn.Linear(d_core, d_model)
        self.star_gate = nn.Parameter(torch.zeros(1, 1, 1, d_model))

    def forward(self, h, visible, deterministic=False):
        mask = visible.transpose(1, 2)[..., None]
        has_source = mask.any(dim=2, keepdim=True)
        source = h.masked_fill(~visible[..., None], 0)
        a = self.mlp1(source.transpose(1, 2))
        logits = a.float().masked_fill(~mask & has_source, -torch.inf)
        probs = logits.softmax(dim=2)
        if self.training and not deterministic and not self.deterministic_train:
            distribution = probs.transpose(-1, -2).flatten(0, 2)
            chosen = torch.multinomial(distribution, 1).unflatten(0, (a.size(0), a.size(1), a.size(3)))
            core = a.gather(2, chosen.transpose(-1, -2)).squeeze(2)
        else:
            core = (probs * a.float()).sum(dim=2).to(a.dtype)
        has_source = has_source.squeeze(2)
        core = core.masked_fill(~has_source, 0)
        projected = self.core_proj(core).masked_fill(~has_source, 0)
        update = self.mlp2(torch.cat((h, core[:, None].expand(-1, h.size(1), -1, -1)), dim=-1))
        return h + self.star_gate.to(update.dtype) * update, core, projected


class LatentSLS(nn.Module):
    """Refine each visible token using its distance to learned latent templates."""

    def __init__(self, d_model, n_templates=8):
        super().__init__()
        self.templates = nn.Parameter(F.normalize(torch.randn(n_templates, d_model), dim=-1))
        self.gate = nn.Linear(d_model + 1, 1)
        self.sls_gate = nn.Parameter(torch.zeros(1, 1, 1, d_model))

    def forward(self, h, visible):
        hidden = ~visible[..., None]
        h = h.masked_fill(hidden, 0)
        with torch.autocast(h.device.type, enabled=False):
            tokens = F.normalize(h.float(), dim=-1, eps=1e-6)
            templates = F.normalize(self.templates.float(), dim=-1, eps=1e-6)
            distance = (2.0 - 2.0 * (tokens @ templates.T)).clamp_min(0.0)
            nearest = distance.amin(-1, keepdim=True)
        gate = self.gate(torch.cat((h, nearest.to(h.dtype)), dim=-1)).sigmoid()
        update = gate * h
        return (h + self.sls_gate.to(update.dtype) * update).masked_fill(hidden, 0)


class HyperspherePrototypeHead(nn.Module):
    """Assign slow states to unit prototypes using temperature-scaled cosine logits."""

    def __init__(self, d_slow, n_prototypes=16, tau=0.1):
        super().__init__()
        self.prototypes = nn.Parameter(F.normalize(torch.randn(n_prototypes, d_slow), dim=-1))
        self.tau = tau

    def forward(self, states):
        with torch.autocast(states.device.type, enabled=False):
            states = F.normalize(states.float(), dim=-1)
            prototypes = F.normalize(self.prototypes.float(), dim=-1)
            return (states @ prototypes.T) / self.tau


class LocalDWConvGate(nn.Module):
    """Mask-aware multi-scale depthwise-separable local transition gate (DynaState v2.2).

    Injects local convolutional inductive bias along the patch axis (k=3, k=5) with strict
    mask isolation (zero leakage from hidden patches) and zero-initialized residual scale.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.norm_in = nn.LayerNorm(d_model)
        self.dw3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
        self.dw5 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.pw = nn.Linear(2 * d_model, d_model)
        self.norm_out = nn.LayerNorm(d_model)
        self.res_scale = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, x: torch.Tensor, visible: torch.Tensor | None = None) -> torch.Tensor:
        # x: [N, P, D], visible: [N, P] bool
        h = self.norm_in(x)
        if visible is not None:
            h = h.masked_fill(~visible[..., None], 0.0)
        ht = h.transpose(1, 2)  # [N, D, P]
        local = torch.cat((F.gelu(self.dw3(ht)), F.gelu(self.dw5(ht))), dim=1).transpose(1, 2)
        out = self.norm_out(self.pw(local))
        if visible is not None:
            out = out.masked_fill(~visible[..., None], 0.0)
        return x + torch.tanh(self.res_scale).to(x.dtype) * out
