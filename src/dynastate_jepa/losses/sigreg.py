"""Sliced Epps–Pulley characteristic-function statistic."""

import torch
from torch import nn
from torch.nn import functional as F


class SIGRegLoss(nn.Module):
    def __init__(self, slices=32, knots=17, normalize_by_batch=True):
        super().__init__()
        if slices < 1 or knots < 2:
            raise ValueError("SIGReg needs positive slice count and at least two knots")
        self.slices = slices
        self.normalize_by_batch = normalize_by_batch
        self.register_buffer("grid", torch.linspace(-5, 5, knots))

    def forward(self, samples):
        with torch.autocast(samples.device.type, enabled=False):
            directions = F.normalize(torch.randn(samples.size(-1), self.slices,
                                                 device=samples.device, dtype=torch.float32), dim=0)
            phase = (samples.float() @ directions).unsqueeze(-1) * self.grid.float()
            gaussian = (-self.grid.float().square() / 2).exp()
            difference = ((phase.cos().mean(0) - gaussian).square()
                          + phase.sin().mean(0).square())
            discrepancy = torch.trapezoid(difference * gaussian, self.grid.float(), dim=-1).mean()
            return discrepancy if self.normalize_by_batch else samples.size(0) * discrepancy
