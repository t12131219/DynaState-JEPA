"""Abstract adapter interface for self-supervised time-series models (LTSF v2 aligned)."""

from __future__ import annotations

import copy
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader


def adaptive_patch_len(context_len: int) -> int:
    """Unified adaptive patch length rule across all patch-based SSL models."""
    if context_len <= 160:
        for cand in (4, 6, 8, 12):
            if context_len % cand == 0:
                return cand
    elif context_len <= 320:
        for cand in (8, 12, 6, 4):
            if context_len % cand == 0:
                return cand
    for cand in (12, 8, 6, 4):
        if context_len % cand == 0:
            return cand
    return 4


def resolve_patch_len(config: Dict[str, Any], context_len: int, default: Optional[int] = None) -> int:
    """Resolve patch_len from config; supports None or 'auto' for unified adaptive patching."""
    raw = config.get("patch_len", None)
    if raw is None or str(raw).lower() == "auto":
        return adaptive_patch_len(context_len) if default is None else int(default)
    return int(raw)


def revin_normalize(x: torch.Tensor, eps: float = 1e-5) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Per-instance, per-channel temporal RevIN for [B, L, C] tensors."""
    mean = x.mean(dim=1, keepdim=True)
    std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + eps)
    return (x - mean) / std, (mean, std)


def apply_channel_mask(x: torch.Tensor, visible_idx: Optional[List[int]]) -> torch.Tensor:
    """Zero out hidden channels in a [B, L, C] tensor without leaking information."""
    if visible_idx is None:
        return x
    mask = torch.zeros(x.size(-1), device=x.device, dtype=x.dtype)
    mask[visible_idx] = 1.0
    return x * mask.view(1, 1, -1)


def subsample_channels(x: torch.Tensor, max_channels: int) -> torch.Tensor:
    """Randomly subsample channels for CI pretraining on high-channel datasets."""
    c = x.size(-1)
    if max_channels <= 0 or c <= max_channels:
        return x
    idx = torch.randperm(c, device=x.device)[:max_channels]
    return x.index_select(-1, idx)


def chunked_channel_apply(
    x: torch.Tensor,
    fn: Callable[[torch.Tensor], torch.Tensor],
    chunk_size: int = 64,
) -> torch.Tensor:
    """Apply a CI encoder ``fn([B, L, c_chunk]) -> [B, c_chunk, ...]`` in chunks."""
    c = x.size(-1)
    if c <= chunk_size:
        return fn(x)
    outputs = []
    for start in range(0, c, chunk_size):
        chunk = x[..., start : start + chunk_size]
        outputs.append(fn(chunk))
    return torch.cat(outputs, dim=1)


class SSLAdapter(ABC):
    """Uniform interface wrapping DynaState-JEPA v1.3 and all SOTA SSL baselines."""

    name: str = "base"
    forecast_mode: str = "per_channel"  # "per_channel" (Flatten-Patch) or "multivariate" (TS2Vec Ridge)

    def __init__(
        self,
        num_channels: int,
        context_len: int,
        config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        self.num_channels = int(num_channels)
        self.context_len = int(context_len)
        self.config = dict(config or {})
        self.seed = int(seed)
        self.model: nn.Module = nn.Identity()
        self.device: torch.device = torch.device("cpu")

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def to(self, device: torch.device) -> "SSLAdapter":
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def eval(self) -> "SSLAdapter":
        self.model.eval()
        return self

    def train_mode(self) -> "SSLAdapter":
        self.model.train()
        return self

    def snapshot_weights(self) -> Dict[str, torch.Tensor]:
        """Return a CPU deep-copy of model weights so each horizon fine-tunes from identical init."""
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def restore_weights(self, state_dict: Dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict(state_dict)

    def backbone_parameters(self) -> List[nn.Parameter]:
        """Parameters updated during end-to-end fine-tuning (excludes frozen EMA target encoders)."""
        return [p for p in self.model.parameters() if p.requires_grad]

    @abstractmethod
    def pretrain_step(
        self,
        x: torch.Tensor,
        step: int,
        total_steps: int,
    ) -> torch.Tensor:
        """Compute scalar self-supervised pretraining loss for one batch ``x: [B, L, C]``."""

    def on_step_end(self, step: int, total_steps: int) -> None:
        """Optional hook after optimizer step (e.g. EMA target update)."""

    def _eval_val_loss(
        self,
        val_loader: DataLoader,
        *,
        total_steps: int,
        use_amp: bool,
        max_batches: int = 8,
    ) -> float:
        """Deterministic validation SSL loss at canonical progress=1.0 without perturbing training RNG."""
        was_training = self.model.training
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None
        np_rng_state = copy.deepcopy(self.rng.bit_generator.state) if hasattr(self, "rng") else None
        saved_ema = getattr(self, "_last_ema", None)

        torch.manual_seed(self.seed + 9999)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed + 9999)
        if hasattr(self, "rng"):
            import numpy as np
            self.rng = np.random.default_rng(self.seed + 9999)

        self.model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for idx, batch in enumerate(val_loader):
                if idx >= max_batches:
                    break
                x = batch[0].to(self.device, non_blocking=True)
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=use_amp):
                    val_loss = self.pretrain_step(x, step=max(0, total_steps - 1), total_steps=total_steps)
                val_item = float(val_loss.detach().item())
                if val_item == val_item and abs(val_item) < 1e9:
                    total += val_item
                    count += 1

        if saved_ema is not None:
            self._last_ema = saved_ema
        if np_rng_state is not None:
            self.rng.bit_generator.state = np_rng_state
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, self.device)
        self.model.train(was_training)
        return total / max(1, count) if count > 0 else float("inf")

    def pretrain(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        *,
        steps: int,
        device: torch.device,
        lr: Optional[float] = None,
        weight_decay: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Standardized AdamW + Warmup/Cosine + AMP + Val Early Stopping pretraining loop."""
        import math
        torch.manual_seed(self.seed)
        self.to(device)
        if bool(self.config.get("random_init", False)) or steps <= 0:
            self.model.eval()
            return {
                "final_loss": None,
                "mean_loss": None,
                "steps": 0,
                "best_step": 0,
                "best_val_loss": None,
                "train_seconds": 0.0,
                "step_ms": 0.0,
                "peak_vram_mb": 0.0,
                "num_params": self.count_parameters(),
                "trainable_params": self.count_trainable_parameters(),
            }
        self.model.train()
        opt_lr = float(lr if lr is not None else self.config.get("lr", 1e-3))
        opt_wd = float(weight_decay if weight_decay is not None else self.config.get("weight_decay", 1e-2))
        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=opt_lr,
            weight_decay=opt_wd,
        )
        warmup_steps = max(1, int(0.10 * steps)) if steps >= 20 else 0

        def _lr_lambda(cur_step: int) -> float:
            if warmup_steps > 0 and cur_step < warmup_steps:
                return 0.1 + 0.9 * float(cur_step + 1) / float(warmup_steps)
            prog = float(cur_step - warmup_steps) / float(max(1, steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        use_amp = self.device.type == "cuda" and bool(self.config.get("use_amp", True))
        scaler = torch.amp.GradScaler(self.device.type, init_scale=1024.0, enabled=use_amp)

        val_early_stop = bool(self.config.get("val_early_stop", True)) and (val_loader is not None) and (steps >= 400)
        val_eval_interval = max(100, int(self.config.get("val_eval_interval", 200)))
        val_min_steps = max(val_eval_interval, int(self.config.get("val_min_steps", int(0.35 * steps))))
        val_patience = max(1, int(self.config.get("val_patience", 3)))
        best_val_loss = float("inf")
        best_state: Optional[Dict[str, torch.Tensor]] = None
        best_step = steps
        no_improve = 0

        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        t0 = time.perf_counter()
        loader_iter = iter(train_loader)
        losses: List[float] = []

        for step in range(steps):
            try:
                batch = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                batch = next(loader_iter)
            x = batch[0].to(self.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=use_amp):
                loss = self.pretrain_step(x, step=step, total_steps=steps)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{self.name} produced non-finite loss at step {step + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if (not use_amp) or (scaler.get_scale() >= old_scale):
                self.on_step_end(step=step, total_steps=steps)
            scheduler.step()
            losses.append(float(loss.detach().item()))

            if val_early_stop and (step + 1) >= val_min_steps and (((step + 1) % val_eval_interval == 0) or (step + 1 == steps)):
                val_loss = self._eval_val_loss(val_loader, total_steps=steps, use_amp=use_amp)
                if val_loss < best_val_loss - 1e-4:
                    best_val_loss = val_loss
                    best_state = self.snapshot_weights()
                    best_step = step + 1
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= val_patience:
                        break

        if best_state is not None:
            self.restore_weights(best_state)
            self.to(device)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - t0
        ran_steps = len(losses)
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(self.device) / (1024.0 ** 2))
            if self.device.type == "cuda"
            else 0.0
        )
        self.model.eval()
        return {
            "final_loss": losses[-1] if losses else None,
            "mean_loss": sum(losses) / max(1, ran_steps),
            "steps": ran_steps,
            "best_step": best_step if best_state is not None else ran_steps,
            "best_val_loss": best_val_loss if best_state is not None else None,
            "train_seconds": elapsed,
            "step_ms": 1000.0 * elapsed / max(1, ran_steps),
            "peak_vram_mb": peak_vram_mb,
            "num_params": self.count_parameters(),
            "trainable_params": self.count_trainable_parameters(),
        }

    @abstractmethod
    def encode_for_forecast(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Differentiable forward pass for Track B (both Frozen Linear Probe & End-to-End Fine-Tune).

        Returns:
          - ``features``: ``[B, C, D_flat]`` (Flatten-Patch features for per-channel models)
            or ``[B, D_global]`` (for multivariate models like TS2Vec).
          - ``norm_stats``: ``(mean, std)`` each ``[B, 1, C]`` for RevIN inverse.
        """

    @abstractmethod
    @torch.no_grad()
    def encode(
        self,
        x: torch.Tensor,
        visible_idx: Optional[List[int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Extract frozen representations for ``x: [B, L, C]`` (Track A OOD_var & synthetic probes)."""

    def encode_for_classification(self, x: torch.Tensor) -> torch.Tensor:
        """Differentiable forward pass returning ``[B, D_global]`` for end-to-end classification FT."""
        return self.encode(x, visible_idx=None)["global_repr"]

    def latent_anomaly_score(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """Return per-timestep per-channel latent errors [B, L, C] when supported."""
        return None
