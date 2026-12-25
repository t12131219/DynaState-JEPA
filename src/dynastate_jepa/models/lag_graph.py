"""Sparse spectral and innovation routing with a straight-through time shift."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .layers import RotaryEmbedding1D, sparsemax


class SparseLagGraphAttention(nn.Module):
    _version = 3

    def __init__(self, d_model, seq_len, top_k=4, lag_window=3, loo_mask=True,
                 lag_rank=8, causal_lag: bool = True, use_innovation: bool = True,
                 fast_spectra: bool = False, patch_len: int | None = None,
                 dual_band_spectra: bool = False, tri_region_moe: bool = False,
                 keep_active_constants: bool = False):
        super().__init__()
        self.top_k, self.lag_window, self.loo_mask = top_k, lag_window, loo_mask
        self.causal_lag = causal_lag or tri_region_moe
        self.use_innovation = use_innovation
        self.fast_spectra = fast_spectra
        self.dual_band_spectra = dual_band_spectra or tri_region_moe
        self.tri_region_moe = tri_region_moe
        self.keep_active_constants = keep_active_constants
        self.last_moe_loss = None
        dual_band_spectra = self.dual_band_spectra
        self.patch_len = patch_len
        if dual_band_spectra and (not patch_len or seq_len % patch_len):
            raise ValueError("Dual-band spectra require a patch length dividing the sequence")
        if not use_innovation:
            self._version = 2
        spec_in = (patch_len // 2 + 1) if (fast_spectra and patch_len is not None) else (seq_len // 2 + 1)
        if dual_band_spectra:
            spec_in = seq_len // patch_len // 2 + 1 + patch_len // 2 + 1
        self.metric = nn.Linear(spec_in, 16 if dual_band_spectra else min(16, spec_in), bias=False)
        self.dist_scale = nn.Parameter(torch.tensor(0.25))
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.low_rank = nn.Linear(d_model, 2 * lag_rank)
        self.lag_bias = nn.Parameter(torch.randn(2 * lag_window + 1, lag_rank, lag_rank) * .02)
        self.edge_q = nn.Linear(d_model, lag_rank)
        self.edge_k = nn.Linear(d_model, lag_rank)
        self.output = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.rope = RotaryEmbedding1D()
        if tri_region_moe:
            self.router = nn.Linear(d_model + 2, 3)
            self.noise_proj = nn.Linear(d_model + 2, 3)
            self.top_p = 0.5
        if use_innovation:
            self.diff_metric = nn.Linear(self.metric.in_features, self.metric.out_features, bias=False)
            with torch.no_grad():
                self.diff_metric.weight.mul_(.1)
            self.corr_scale = nn.Parameter(torch.tensor(.5))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, *args):
        # v1 checkpoints used a fixed frequency-distance penalty.
        scale = prefix + "dist_scale"
        if local_metadata.get("version", 1) < 2 and scale not in state_dict:
            state_dict[scale] = self.dist_scale.new_tensor(math.log(math.expm1(1.)))
        if self.use_innovation and local_metadata.get("version", 1) < 3:
            state_dict.setdefault(prefix + "diff_metric.weight", torch.zeros_like(self.diff_metric.weight))
            state_dict.setdefault(prefix + "corr_scale", self.corr_scale.detach().clone())
        super()._load_from_state_dict(state_dict, prefix, local_metadata, *args)

    @staticmethod
    def _innovations(raw):
        return F.pad(raw.diff(dim=1), (0, 0, 1, 0))

    def _project_spectra(self, samples, diff, prefix_ends=None):
        if prefix_ends is not None:
            positions = torch.arange(samples.size(-1), device=samples.device)
            prefix_mask = positions >= prefix_ends[:, None, None]
            samples = samples[:, None].masked_fill(prefix_mask, 0)
            if diff is not None:
                diff = diff[:, None].masked_fill(prefix_mask, 0)
        amplitude = F.normalize(torch.fft.rfft(samples, dim=-1).abs(), dim=-1)
        features = self.metric(amplitude)
        if diff is not None:
            diff_amplitude = F.normalize(torch.fft.rfft(diff, dim=-1).abs(), dim=-1)
            features = features + self.diff_metric(diff_amplitude)
        return features

    def _dual_band_amplitudes(self, samples, prefix):
        b, t, c = samples.shape
        patches = samples.float().reshape(b, t // self.patch_len, self.patch_len, c)
        patch_means = patches.mean(dim=2)
        if prefix:
            positions = torch.arange(patches.size(1), device=samples.device)
            future = positions[None, :] > positions[:, None]
            macro_input = patch_means[:, None].masked_fill(future[None, :, :, None], 0)
            macro = torch.fft.rfft(macro_input, dim=2).abs().transpose(2, 3)
        else:
            macro = torch.fft.rfft(patch_means, dim=1).abs().transpose(1, 2)
            macro = macro[:, None].expand(-1, patches.size(1), -1, -1)
        micro = torch.fft.rfft(patches, dim=2).abs().transpose(2, 3)
        return torch.cat((F.normalize(macro, dim=-1, eps=1e-6),
                          F.normalize(micro, dim=-1, eps=1e-6)), dim=-1)

    def frequency_features(self, raw, patches=None, *, diff=None):
        if self.dual_band_spectra:
            if self.use_innovation:
                diff = self._innovations(raw.float()) if diff is None else diff
                spectra, innovations = self._dual_band_amplitudes(
                    torch.cat((raw, diff), dim=0), prefix=patches is not None).chunk(2, dim=0)
                features = self.metric(spectra) + self.diff_metric(innovations)
            else:
                features = self.metric(self._dual_band_amplitudes(raw, prefix=patches is not None))
            return features if patches is not None else features.mean(dim=1)
        if self.fast_spectra and patches is not None:
            # v1.5 fast causal patch-level cumulative power spectrum: 1 rfft launch instead of 7x nested checkpoints.
            b, t, c = raw.shape
            raw_p = raw.float().reshape(b, patches, t // patches, c).permute(0, 1, 3, 2)  # [B, P, C, patch_len]
            amp2 = torch.fft.rfft(raw_p, dim=-1).abs().square()
            cum_amp = F.normalize(amp2.cumsum(dim=1).clamp_min(1e-8).sqrt(), dim=-1)
            features = self.metric(cum_amp)
            if self.use_innovation:
                d_raw = (self._innovations(raw.float()) if diff is None else diff.float())
                diff_p = d_raw.reshape(b, patches, t // patches, c).permute(0, 1, 3, 2)
                d_amp2 = torch.fft.rfft(diff_p, dim=-1).abs().square()
                d_cum = F.normalize(d_amp2.cumsum(dim=1).clamp_min(1e-8).sqrt(), dim=-1)
                features = features + self.diff_metric(d_cum)
            return features
        samples = raw.transpose(1, 2).float()
        if self.use_innovation:
            diff = (self._innovations(raw) if diff is None else diff).transpose(1, 2).float()
        if patches is None:
            return self._project_spectra(samples, diff)
        # Keep the FFT grid fixed while evaluating a bounded number of prefixes at a time.
        ends = (torch.arange(patches, device=raw.device) + 1) * (raw.size(1) // patches)
        features = []
        for block in ends.split(4):
            if torch.is_grad_enabled() and patches > 4:
                projected = checkpoint(self._project_spectra, samples, diff, block, use_reentrant=False)
            else:
                projected = self._project_spectra(samples, diff, block)
            features.append(projected)
        return torch.cat(features, dim=1)

    def _exclude_constant_sources(self, raw, sample_visible, source_visible, p):
        def sums(values):
            values = values.reshape(raw.size(0), p, -1, raw.size(-1)).sum(2)
            return values.cumsum(1) if self.causal_lag else values.sum(1)

        count = sums(sample_visible).clamp_min(1)
        # Center on the first visible sample to avoid cancellation for constant channels.
        first = sample_visible.int().argmax(dim=1, keepdim=True)
        offset = raw.float().gather(1, first)
        centered = (raw.float() - offset).masked_fill(~sample_visible, 0)
        variance = sums(centered.square()) / count - (sums(centered) / count).square()
        if self.keep_active_constants:
            abs_mean = (sums(raw.float().masked_fill(~sample_visible, 0)) / count).abs()
            variable = ((variance >= 1e-12) | (abs_mean >= 0.25)) & source_visible
        else:
            variable = (variance >= 1e-12) & source_visible
        return torch.where(variable.any(-1, keepdim=True), variable, source_visible)

    @torch.no_grad()
    def _route(self, features, source_visible, k):
        channels = features.size(-2)
        routed = []
        block_size = max(128, 4 * k) if self.fast_spectra or self.dual_band_spectra else 4 * k
        # Exact top-k search with a bounded receiver block and no saved pairwise distances.
        for start in range(0, channels, block_size):
            receivers = features[..., start:start + block_size, :]
            distance = torch.cdist(receivers, features).square()
            distance = distance.masked_fill(~source_visible.unsqueeze(-2), 1e6)
            if self.loo_mask:
                width = receivers.size(-2)
                diagonal = torch.eye(width, dtype=torch.bool, device=features.device)
                diagonal = F.pad(diagonal, (start, channels - start - width))
                distance = distance.masked_fill(diagonal, torch.inf)
            if self.dual_band_spectra and k < channels:
                # Drop ambiguous cutoff ties so routing does not depend on channel order.
                ranked = distance.topk(k + 1, largest=False)
                chosen = ranked.indices[..., :k]
                tied = ranked.values[..., :k] == ranked.values[..., k:]
                routed.append(chosen.masked_fill(tied, -1))
            else:
                routed.append(distance.topk(k, largest=False).indices)
        return torch.cat(routed, dim=-2)

    def _mix_regions(self, tokens, spatial, lagged, available, correlations):
        if correlations:
            corr = torch.stack(correlations, dim=-1).flatten(-2)
            valid = corr.isfinite()
            maximum = corr.amax(-1).masked_fill(~valid.any(-1), 0)
            mean = corr.masked_fill(~valid, 0).sum(-1) / valid.sum(-1).clamp_min(1)
        else:
            maximum = mean = torch.zeros_like(tokens[..., 0])
        inputs = torch.cat((tokens, maximum[..., None].to(tokens.dtype),
                            mean[..., None].to(tokens.dtype)), dim=-1)
        logits = self.router(inputs).float()
        if self.training:
            noise = F.softplus(self.noise_proj(inputs).float())
            logits = logits + noise * torch.randn_like(noise)
        probs = logits.masked_fill(~available, -torch.inf).softmax(-1)
        ranked, order = probs.sort(dim=-1, descending=True)
        keep = (ranked.cumsum(-1) - ranked < self.top_p) & (ranked > 0)
        # Keep equally probable experts together at the cutoff.
        cutoff = ranked.masked_fill(~keep, torch.inf).amin(-1, keepdim=True)
        kept = ranked.masked_fill(ranked < cutoff, 0)
        sparse = torch.zeros_like(probs).scatter(-1, order, kept / kept.sum(-1, keepdim=True))
        weights = sparse.detach() + (probs - probs.detach())
        importance = probs.mean(dim=(0, 1, 2))
        active = available.any(dim=(0, 1, 2))
        # Balance experts that can receive traffic in this batch.
        self.last_moe_loss = (active.sum() * importance.square().sum() - 1).clamp_min(0)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(-1).mean()
        self.last_moe_loss = self.last_moe_loss + 0.1 * entropy
        experts = torch.stack((tokens, spatial, lagged), dim=-2)
        return (weights.to(experts.dtype)[..., None] * experts).sum(-2)

    def forward(self, tokens, raw, visible=None, tau_s=1., return_dense=True, *, return_moe_loss=False):
        """Return patch-wise neighbors in causal mode and window-wise neighbors otherwise."""
        b, c, p, d = tokens.shape
        if visible is None:
            visible = torch.ones((b, c, p), device=tokens.device, dtype=torch.bool)
        k = min(self.top_k, c - int(self.loo_mask))
        positions = torch.arange(p, device=tokens.device)
        neighbor_patches = (p,) if self.causal_lag else ()
        if k == 0:
            result = tokens, tokens.new_zeros(b, p, c, c) if return_dense else None, (
                tokens.new_empty(b, p, c, 0)), torch.empty(
                    b, *neighbor_patches, c, 0, device=tokens.device, dtype=torch.long)
            if self.tri_region_moe:
                self.last_moe_loss = tokens.new_zeros((), dtype=torch.float32)
            return (*result, self.last_moe_loss) if return_moe_loss else result
        patch_visible = visible.transpose(1, 2)
        sample_visible = patch_visible.repeat_interleave(raw.size(1) // p, dim=1)
        raw = raw.masked_fill(~sample_visible, 0)
        diff, patch_diff = None, None
        if self.use_innovation:
            # Skip differences across hidden samples to avoid introducing mask-boundary jumps.
            consecutive = F.pad(sample_visible[:, 1:] & sample_visible[:, :-1], (0, 0, 1, 0))
            diff = self._innovations(raw.float()).masked_fill(~consecutive, 0)
            patches = diff.transpose(1, 2).reshape(b, c, p, -1).transpose(1, 2)
            patch_diff = F.normalize(patches - patches.mean(-1, keepdim=True), dim=-1, eps=1e-6)
        if self.causal_lag:
            features = self.frequency_features(raw, p, diff=diff).float()
            source_visible = patch_visible.cumsum(1) > 0
        else:
            features = self.frequency_features(raw, diff=diff).float()
            source_visible = visible.any(-1)
        if self.dual_band_spectra:
            source_visible = self._exclude_constant_sources(raw, sample_visible, source_visible, p)
        neighbors = self._route(features, source_visible, k)
        if self.dual_band_spectra:
            # Receiver indices serve only to reject self edges and fill diagnostic placeholders.
            receiver = tokens.new_ones((c, 1), dtype=torch.long).cumsum(0) - 1
            routed = neighbors >= 0
            neighbors = neighbors.clamp_min(0)
            routed = routed & source_visible.gather(-1, neighbors.flatten(-2)).reshape_as(neighbors)
            if self.loo_mask:
                routed = routed & (neighbors != receiver)
            if not self.causal_lag:
                routed = routed[:, None]
        batch = torch.arange(b, device=tokens.device)[:, None, None, None]
        if self.causal_lag:
            patch_neighbors = neighbors
            source_features = features[batch, positions[None, :, None, None], neighbors]
            prior = (features.unsqueeze(-2) - source_features).square().sum(-1)
        else:
            patch_neighbors = neighbors[:, None].expand(-1, p, -1, -1)
            source_features = features[batch.squeeze(1), neighbors]
            prior = (features.unsqueeze(-2) - source_features).square().sum(-1)[:, None]
        x = self.norm(tokens)
        q, keys, values = self.qkv(x).chunk(3, -1)
        q, keys = self.rope(q).transpose(1, 2), self.rope(keys).transpose(1, 2)
        values = values.transpose(1, 2)
        u, v = self.low_rank(x.transpose(1, 2)).chunk(2, -1)
        start_offset, end_offset = -self.lag_window, 0 if self.causal_lag else self.lag_window
        offsets = range(start_offset, end_offset + 1)
        scores, validity, source_positions, correlations = [], [], [], []
        corr_weight = F.softplus(self.corr_scale) if patch_diff is not None else None
        for index, offset in enumerate(offsets):
            shifted = (positions + offset)[None, :, None, None]
            take = shifted.clamp(0, p - 1)
            valid = patch_visible[batch, take, patch_neighbors] & (shifted >= 0) & (shifted < p)
            if self.dual_band_spectra:
                valid = valid & routed
            content = (q.unsqueeze(-2) * keys[batch, take, patch_neighbors]).sum(-1) / d**.5
            relative = ((u @ self.lag_bias[index]).unsqueeze(-2) * v[batch, take, patch_neighbors]).sum(-1)
            score = content + relative
            if patch_diff is not None and offset <= 0:
                source_diff = patch_diff[batch, take, patch_neighbors]
                corr = (patch_diff.unsqueeze(-2) * source_diff).sum(-1)
                score = score.float() + corr_weight * corr
                correlations.append(corr.masked_fill(~valid, -torch.inf))
            scores.append(score)
            validity.append(valid)
            source_positions.append(take)
        valid = torch.stack(validity, dim=-1)
        logits = torch.stack(scores, dim=-1).float().masked_fill(~valid, -1e9)
        probs = (logits / max(float(tau_s), .01)).softmax(-1) * valid
        edge_q = self.edge_q(x).transpose(1, 2).unsqueeze(-2)
        edge_k = self.edge_k(x).transpose(1, 2)[batch, positions[None, :, None, None], patch_neighbors]
        edge_logits = (edge_q * edge_k).sum(-1).float() / edge_q.size(-1)**.5
        edge_logits = edge_logits - F.softplus(self.dist_scale) * prior
        if correlations:
            best_corr = torch.stack(correlations, dim=-1).amax(-1)
            edge_logits = edge_logits + corr_weight * best_corr.masked_fill(~best_corr.isfinite(), 0.)
        eligible = valid.any(-1)
        edge = sparsemax(edge_logits.masked_fill(~eligible, -1e9)) * eligible
        if self.tri_region_moe:
            spatial_valid = valid[..., -1]
            spatial_weights = sparsemax(edge_logits.masked_fill(~spatial_valid, -1e9)) * spatial_valid
            spatial = torch.einsum("bpck,bpckd->bpcd", spatial_weights.to(tokens.dtype),
                                   values[batch, source_positions[-1], patch_neighbors])
            lagged = torch.zeros_like(spatial)
            lag_valid = valid[..., :-1].any(-1)
            if self.lag_window:
                lag_edge = sparsemax(edge_logits.masked_fill(~lag_valid, -1e9)) * lag_valid
                lag_probs = (logits[..., :-1] / max(float(tau_s), .01)).softmax(-1) * valid[..., :-1]
                for index, take in enumerate(source_positions[:-1]):
                    weights = (lag_edge * lag_probs[..., index]).to(tokens.dtype)
                    lagged = lagged + torch.einsum("bpck,bpckd->bpcd", weights,
                                                   values[batch, take, patch_neighbors])
            available = torch.stack((torch.ones_like(eligible[..., 0]), spatial_valid.any(-1),
                                     lag_valid.any(-1)), dim=-1)
            output = self._mix_regions(tokens.transpose(1, 2), self.output(spatial),
                                       self.output(lagged), available, correlations).transpose(1, 2)
        else:
            best = logits.argmax(-1)
            hard = F.one_hot(best, len(scores)).to(probs.dtype) * valid
            shift_weights = (hard + (probs - probs.detach())).to(tokens.dtype)
            # Aggregate each shift separately to keep the wide values free of a lag axis.
            mixed = torch.zeros_like(tokens.transpose(1, 2))
            for index, take in enumerate(source_positions):
                weights = (edge * shift_weights[..., index]).to(tokens.dtype)
                mixed = mixed + torch.einsum("bpck,bpckd->bpcd", weights,
                                             values[batch, take, patch_neighbors])
            output = tokens + self.output(mixed.transpose(1, 2))
        graph = None
        if return_dense:
            graph = (edge.new_zeros(b, p, c, c).scatter_add(-1, patch_neighbors, edge)
                     if self.dual_band_spectra else
                     edge.new_zeros(b, p, c, c).scatter(-1, patch_neighbors, edge))
        offset_grid = torch.arange(start_offset, end_offset + 1, device=tokens.device, dtype=probs.dtype)
        lag = (probs * offset_grid).sum(-1).masked_fill(~eligible, 0).clamp(start_offset, end_offset)
        if self.dual_band_spectra:
            neighbors = torch.where(routed if self.causal_lag else routed[:, 0], neighbors, receiver)
        result = output, graph, lag, neighbors
        return (*result, self.last_moe_loss) if return_moe_loss else result
