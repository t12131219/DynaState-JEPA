"""Direct relative-time cross-attention in a narrow bottleneck."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .layers import AdaLNZero, sinusoidal


class DeltaBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width)
        self.kv = nn.Linear(width, 2 * width)
        self.delta = nn.Linear(width, 2 * heads)
        self.memory_norm = nn.LayerNorm(width)
        self.ada = AdaLNZero(width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x, memory, relative, allowed):
        n, q, d = x.shape
        h = self.heads
        keys, values = self.kv(self.memory_norm(memory)).chunk(2, -1)
        query = self.q(x).reshape(n, q, h, d // h)
        keys = keys.reshape(n, -1, h, d // h)
        values = values.reshape(n, -1, h, d // h)
        bias, scale = self.delta(relative).chunk(2, dim=-1)
        score = torch.einsum("nqhd,nphd->nqph", query, keys) / (d // h)**.5 + bias
        weights = score.float().masked_fill(~allowed[..., None], -1e9).softmax(dim=2)
        weights = (weights * allowed[..., None]).to(x.dtype)
        mixed = torch.einsum("nqph,nphd->nqhd", weights * (1 + scale.tanh()), values)
        condition = torch.einsum("nqp,nqpd->nqd", weights.mean(-1), relative)
        modulated, gate = self.ada(mixed.reshape(n, q, d), condition)
        x = x + self.out(modulated * (1 + gate))
        return x + self.ff(x)


class DeltaTAdaLNPredictor(nn.Module):
    def __init__(self, d_model=128, d_slow=48, d_fast=80, d_pred=64, n_heads=4,
                 use_delta=True, permutation_equivariant: bool = False):
        super().__init__()
        self.width, self.use_delta = d_pred, use_delta
        self.permutation_equivariant = permutation_equivariant
        self.inputs = nn.ModuleDict({name: nn.Linear(width, d_pred)
                                     for name, width in (("slow", d_slow), ("fast", d_fast),
                                                         ("all", d_model))})
        self.outputs = nn.ModuleDict({name: nn.Linear(d_pred, layer.in_features)
                                      for name, layer in self.inputs.items()})
        self.channel_query = nn.Linear(d_pred, d_pred, bias=False)
        self.query = nn.Parameter(torch.randn(d_pred) * .02)
        self.blocks = nn.ModuleList(DeltaBlock(d_pred, n_heads) for _ in range(2))

    def forward(self, z, visible, positions, space="all", horizon=None, delta_override=None):
        b, c, p, _ = z.shape
        mem = self.inputs[space](z)
        gaps = positions.unsqueeze(-1) - torch.arange(p, device=z.device)
        if gaps.ndim == 2:
            gaps = gaps.expand(b, -1, -1)
        eligible = visible[:, :, None, :].expand(-1, -1, gaps.size(1), -1)
        if horizon is not None:
            past = eligible & (gaps[:, None] > 0)
            eligible = torch.where(past.any(-1, keepdim=True), past, eligible)
            distance = (gaps - horizon).abs().float()[:, None].masked_fill(~eligible, torch.inf)
            tolerance = max(0, horizon // 2)
            nearest = distance.amin(-1, keepdim=True)
            eligible = eligible & (distance <= nearest.clamp_min(tolerance))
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
        for block in self.blocks:
            args = (query, mem.flatten(0, 1), relative, eligible.flatten(0, 1))
            query = (checkpoint(block, *args, use_reentrant=False)
                     if self.training and torch.is_grad_enabled() else block(*args))
        return self.outputs[space](query).reshape(b, c, gaps.size(1), -1)
