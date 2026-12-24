"""Direct relative-time cross-attention in a narrow bottleneck."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .layers import AdaLNZero, sinusoidal


class DeltaBlock(nn.Module):
    def __init__(self, width, heads, unclamped_horizon: bool = False, dropout: float = 0.0,
                 multi_depth: bool = False, context_head: bool = False):
        super().__init__()
        self.heads = heads
        self.multi_depth = multi_depth
        self.context_head = context_head
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.decay_raw = nn.ParameterDict()
        if unclamped_horizon:
            fast = torch.logspace(-1.7, -0.5, heads)
            for space, decay in (("fast", fast), ("slow", fast / 8), ("all", fast / 2)):
                self.decay_raw[space] = nn.Parameter(torch.expm1(decay).log())
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.delta = nn.Linear(width, 2 * heads)
        self.memory_norm = nn.LayerNorm(width)
        self.ada = AdaLNZero(width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))
        if dropout:
            self.ff.insert(3, nn.Dropout(dropout))

    def forward(self, x, memory, relative, allowed, gaps=None, space="all"):
        n, q, d = x.shape
        h = self.heads
        keys, values = self.kv(self.memory_norm(memory)).chunk(2, -1)
        query = self.q(x).reshape(n, q, h, d // h)
        keys = keys.reshape(n, -1, h, d // h)
        values = values.reshape(n, -1, h, d // h)
        bias, scale = self.delta(relative).chunk(2, dim=-1)
        score = torch.einsum("nqhd,nphd->nqph", query.float(), keys.float()) / (d // h)**.5 + bias.float()
        if gaps is not None:
            decay = F.softplus(self.decay_raw[space].float())
            score = score.float() - gaps.abs().float()[..., None] * decay
        weights = score.float().masked_fill(~allowed[..., None], -1e9).softmax(dim=2)
        weights = self.dropout((weights * allowed[..., None]).to(x.dtype))
        mixed = torch.einsum("nqph,nphd->nqhd", weights * (1 + scale.tanh()), values)
        condition = torch.einsum("nqp,nqpd->nqd", weights.mean(-1), relative)
        modulated, gate = self.ada(mixed.reshape(n, q, d), condition)
        x = x + self.out(modulated * (1 + gate))
        return x + self.ff(x)


class StructuredKoopman(nn.Module):
    """Identity slow dynamics and damped two-dimensional fast rotations."""

    def __init__(self, d_fast, *, wide_freq: bool = False):
        super().__init__()
        pairs = d_fast // 2
        self.sigma = nn.Parameter(torch.full((pairs,), -3.0))
        if wide_freq:
            # Cover low-frequency weekly cycles up to Nyquist (pi rad/patch, e.g. 24h at patch_len=12).
            omega = torch.logspace(math.log10(0.05), math.log10(math.pi), pairs)
        else:
            omega = torch.linspace(0.05, 0.5, pairs)
        self.omega = nn.Parameter(omega)

    def forward(self, z_slow, z_fast, delta_t):
        paired_width = 2 * self.omega.numel()
        dtype = torch.promote_types(z_fast.dtype, torch.float32)
        pairs = z_fast[..., :paired_width].to(dtype).unflatten(-1, (self.omega.numel(), 2))
        x, y = pairs.unbind(-1)
        time = delta_t.to(dtype)[..., None]
        phase = time * self.omega.to(dtype)
        decay = (-F.softplus(self.sigma.to(dtype)) * time.abs()).exp()
        cos, sin = phase.cos(), phase.sin()
        rotated = torch.stack((decay * (cos * x - sin * y), decay * (sin * x + cos * y)), -1)
        fast = torch.cat((rotated.flatten(-2).to(z_fast.dtype), z_fast[..., paired_width:]), -1)
        return z_slow, fast


class DeltaTAdaLNPredictor(nn.Module):
    def __init__(self, d_model=128, d_slow=48, d_fast=80, d_pred=64, n_heads=4,
                 use_delta=True, permutation_equivariant: bool = False,
                 unclamped_horizon: bool = False, dropout: float = 0.0,
                 multi_depth: bool = False, context_head: bool = False,
                 koopman_prior: bool = False, wide_freq: bool = False):
        super().__init__()
        self.width, self.use_delta = d_pred, use_delta
        self.permutation_equivariant = permutation_equivariant
        self.unclamped_horizon = unclamped_horizon
        self.inputs = nn.ModuleDict({name: nn.Linear(width, d_pred)
                                     for name, width in (("slow", d_slow), ("fast", d_fast),
                                                         ("all", d_model))})
        self.outputs = nn.ModuleDict({name: nn.Linear(d_pred, layer.in_features)
                                      for name, layer in self.inputs.items()})
        self.channel_query = nn.Linear(d_pred, d_pred, bias=False)
        self.query = nn.Parameter(torch.randn(d_pred) * .02)
        self.blocks = nn.ModuleList(
            DeltaBlock(d_pred, n_heads, unclamped_horizon, dropout, multi_depth, context_head)
            for _ in range(2))
        self.outputs_depth = nn.ModuleDict(
            {level: nn.Linear(d_model, d_model) for level in ("tok", "h_L1")}
            if multi_depth else {})
        self.outputs_context = nn.Linear(d_model, d_model) if context_head else None
        self.koopman_prior = koopman_prior
        if koopman_prior:
            self.d_slow = d_slow
            self.koopman = StructuredKoopman(d_fast, wide_freq=wide_freq)
            self.koopman_gate = nn.Parameter(torch.zeros(1, 1, 1, d_model))

    def predict_levels(self, latent):
        with torch.autocast(latent.device.type, enabled=False):
            latent = latent.float()
            levels = {level: head(latent) for level, head in self.outputs_depth.items()}
            levels["latent"] = latent
            if self.outputs_context is not None:
                levels["context"] = self.outputs_context(latent)
            return levels

    def forward(self, z, visible, positions, space="all", horizon=None, delta_override=None):
        with torch.autocast(z.device.type, enabled=False):
            return self._forward_fp32(z.float(), visible, positions, space, horizon, delta_override)

    def _forward_fp32(self, z, visible, positions, space="all", horizon=None, delta_override=None):
        b, c, p, _ = z.shape
        mem = self.inputs[space](z)
        gaps = positions.unsqueeze(-1) - torch.arange(p, device=z.device)
        if gaps.ndim == 2:
            gaps = gaps.expand(b, -1, -1)
        eligible = visible[:, :, None, :].expand(-1, -1, gaps.size(1), -1)
        if horizon is not None and not self.unclamped_horizon:
            past = eligible & (gaps[:, None] > 0)
            eligible = torch.where(past.any(-1, keepdim=True), past, eligible)
            distance = (gaps - horizon).abs().float()[:, None].masked_fill(~eligible, torch.inf)
            tolerance = max(0, horizon // 2)
            nearest = distance.amin(-1, keepdim=True)
            eligible = eligible & (distance <= nearest.clamp_min(tolerance))
        if self.koopman_prior:
            causal_memory = eligible & (gaps[:, None] >= 0)
        if delta_override is not None:
            gaps = delta_override
        relative = sinusoidal(gaps, self.width).to(mem.dtype)
        if not self.use_delta:
            relative = torch.zeros_like(relative)
        relative = relative[:, None].expand(-1, c, -1, -1, -1).flatten(0, 1)
        if self.permutation_equivariant:
            # v1.5: Permutation-equivariant channel query from visible memory summary (no integer arange(c) poisoning).
            vis_f = visible[..., None].to(mem.dtype)
            vis_summary = (mem * vis_f).sum(dim=2) / vis_f.sum(dim=2).clamp_min(1.0)  # [B, C, d_pred]
            query = self.query[None, None, :] + self.channel_query(vis_summary)
            query = query[:, :, None, :].expand(-1, -1, gaps.size(1), -1).flatten(0, 1)
        else:
            query = self.query + self.channel_query(sinusoidal(torch.arange(c, device=z.device),
                                                              self.width).to(mem.dtype))
            query = query[None, :, None].expand(b, -1, gaps.size(1), -1).flatten(0, 1)
        context = (mem.flatten(0, 1), relative, eligible.flatten(0, 1))
        if self.unclamped_horizon:
            time_gaps = gaps[:, None].expand(-1, c, -1, -1).flatten(0, 1)
            context += (time_gaps, space)
        for block in self.blocks:
            query = (checkpoint(block, query, *context, use_reentrant=False)
                     if self.training and torch.is_grad_enabled() else block(query, *context))
        output = self.outputs[space](query).reshape(b, c, gaps.size(1), -1)
        if self.koopman_prior:
            # The skip starts at the latest eligible observation at or before the query.
            indices = torch.arange(p, device=z.device).masked_fill(~causal_memory, -1).amax(-1)
            source = indices.clamp_min(0)
            anchor = z.gather(2, source[..., None].expand(-1, -1, -1, z.size(-1)))
            delta = gaps[:, None].expand(-1, c, -1, -1).gather(-1, source[..., None]).squeeze(-1)
            gate = self.koopman_gate.to(output.dtype)
            if space == "fast":
                _, anchor = self.koopman(None, anchor, delta)
                gate = gate[..., self.d_slow:]
            elif space == "slow":
                gate = gate[..., :self.d_slow]
            else:
                slow, fast = anchor.split((self.d_slow, z.size(-1) - self.d_slow), -1)
                anchor = torch.cat(self.koopman(slow, fast, delta), dim=-1)
            output = output + gate * anchor.masked_fill(indices[..., None] < 0, 0)
        return output
