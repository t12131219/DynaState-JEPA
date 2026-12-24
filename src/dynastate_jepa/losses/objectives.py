"""Visibility protocols and the three-term pretraining objective."""

import torch


class MaskGenerator:
    def __init__(self, p_ch=.15, short_horizon=1, gamma=True, cross_channel=True,
                 proportional_mask: bool = False, suffix_prob: float = 0.0,
                 mode_probs=None):
        self.p_ch, self.short_horizon, self.gamma = p_ch, short_horizon, gamma
        self.cross_channel = cross_channel
        self.proportional_mask = proportional_mask
        self.suffix_prob = suffix_prob
        self.mode_probs = tuple(float(v) for v in mode_probs) if mode_probs is not None else None

    def __call__(self, batch, patches, channels, device=None, generator=None):
        if patches < 2 or channels < 1:
            raise ValueError("Masking requires at least two patches and one channel")
        random = dict(device=device, generator=generator)
        if self.mode_probs is not None and self.gamma:
            probs = torch.tensor(self.mode_probs, device=device, dtype=torch.float32)
            kind = torch.multinomial(probs, batch, replacement=True, generator=generator)
        else:
            kind = torch.randint(3 if self.gamma else 2, (batch,), **random)
        if channels == 1 or not self.cross_channel:
            kind.fill_(1)
        order = torch.rand(batch, channels, **random).argsort(-1)
        if self.proportional_mask and channels > 1:
            n_hid = max(1, min(channels - 1, int(round(0.25 * channels))))
            hidden = order < n_hid
        else:
            hidden = order == 0
        time = torch.arange(patches, device=device)
        block_len = max(1, int(round(0.35 * patches))) if self.proportional_mask else max(1, patches // 4)
        max_start = max(2, patches - block_len + 1)
        start = torch.randint(1, max_start, (batch, 1), **random)
        if self.suffix_prob > 0.0:
            use_suffix = torch.rand((batch, 1), **random) < self.suffix_prob
            suffix_start = torch.full_like(start, max(1, patches - block_len))
            start = torch.where(use_suffix, suffix_start, start)
        block = (time >= start) & (time < start + block_len)
        alpha, beta, gamma = (kind == i for i in range(3))
        targets = ((alpha[:, None, None] & hidden[:, :, None]).expand(-1, -1, patches)
                   | (beta[:, None, None] & block[:, None, :])
                   | (gamma[:, None, None] & hidden[:, :, None] & block[:, None, :]))
        visible = ~targets & ~(gamma[:, None, None] & (hidden[:, :, None] | block[:, None, :]))
        dropped = torch.rand(batch, channels, **random) < self.p_ch
        candidate = visible & ~dropped[:, :, None]
        visible = torch.where(candidate.any(dim=(1, 2), keepdim=True), candidate, visible)
        return {"visible": visible, "target": targets, "kind": kind,
                "short_horizon": self.short_horizon, "long_horizon": 4 * self.short_horizon}


def compute_mvp_loss(prediction, target, sigreg=None, reconstruction=None,
                     raw_target=None, sig_weight=.05, rec_weight=.5,
                     slot_ortho=None, slot_ortho_weight: float = 0.0):
    pred_loss = (prediction - target).abs().mean()
    zero = pred_loss.new_zeros(())
    sig_loss = sigreg if sigreg is not None else zero
    rec_loss = (reconstruction - raw_target).abs().mean() if reconstruction is not None else zero
    ortho_loss = slot_ortho if slot_ortho is not None else zero
    total = pred_loss + sig_weight * sig_loss + rec_weight * rec_loss + slot_ortho_weight * ortho_loss
    return {"loss": total,
            "pred_loss": pred_loss, "sigreg_loss": sig_loss, "recon_loss": rec_loss,
            "slot_ortho_loss": ortho_loss}
