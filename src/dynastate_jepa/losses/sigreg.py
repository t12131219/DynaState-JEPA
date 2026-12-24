"""Sliced Epps–Pulley characteristic-function statistic."""

import torch
from torch import nn
from torch.nn import functional as F


class SIGRegLoss(nn.Module):
    def __init__(self, slices=32, knots=17, normalize_by_batch=True, half_interval: bool = False):
        super().__init__()
        if slices < 1 or knots < 2:
            raise ValueError("SIGReg needs positive slice count and at least two knots")
        self.slices = slices
        self.normalize_by_batch = normalize_by_batch
        self.half_interval = half_interval
        if half_interval:
            grid = torch.linspace(0.0, 3.0, knots)
            dt = 3.0 / (knots - 1)
            weights = torch.full((knots,), 2.0 * dt)
            weights[0] = weights[-1] = dt
            self.register_buffer("weights", weights * torch.exp(-0.5 * grid.square()))
        else:
            grid = torch.linspace(-5, 5, knots)
        self.register_buffer("grid", grid)

    def forward(self, samples, effective_batch: int | None = None):
        with torch.autocast(samples.device.type, enabled=False):
            directions = F.normalize(torch.randn(samples.size(-1), self.slices,
                                                 device=samples.device, dtype=torch.float32), dim=0)
            if self.half_interval:
                # [..., B, D] keeps each timestep's empirical distribution separate.
                phase = (samples.float() @ directions).unsqueeze(-1) * self.grid.float()
                gaussian = (-0.5 * self.grid.float().square()).exp()
                difference = ((phase.cos().mean(-3) - gaussian).square()
                              + phase.sin().mean(-3).square())
                discrepancy = (difference * self.weights.float()).sum(-1).mean()
                scale = samples.size(-2) if effective_batch is None else int(effective_batch)
                return discrepancy if self.normalize_by_batch else scale * discrepancy
            phase = (samples.float() @ directions).unsqueeze(-1) * self.grid.float()
            gaussian = (-self.grid.float().square() / 2).exp()
            difference = ((phase.cos().mean(0) - gaussian).square()
                          + phase.sin().mean(0).square())
            discrepancy = torch.trapezoid(difference * gaussian, self.grid.float(), dim=-1).mean()
            scale = samples.size(0) if effective_batch is None else int(effective_batch)
            return discrepancy if self.normalize_by_batch else scale * discrepancy
