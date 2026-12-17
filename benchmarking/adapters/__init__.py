"""Adapter registry for SOTA time-series SSL benchmarking."""

from __future__ import annotations

from typing import Any, Dict, Optional, Type

from .base import SSLAdapter
from .dynastate_adapter import DynaStateAdapter, DynaStateV14Adapter, DynaStateV15Adapter
from .dynastate_v2_adapter import DynaStateV2Adapter
from .shufflemtm_adapter import ShuffleMTMAdapter
from .tfc_adapter import TFCAdapter
from .ts2vec_adapter import TS2VecAdapter
from .tsjepa_adapter import TSJEPAAdapter

ADAPTER_REGISTRY: Dict[str, Type[SSLAdapter]] = {
    "dynastate_v1_3": DynaStateAdapter,
    "dynastate_v1_4": DynaStateV14Adapter,
    "dynastate_v1_5": DynaStateV15Adapter,
    "dynastate_v2": DynaStateV2Adapter,
    "ts2vec": TS2VecAdapter,
    "tfc": TFCAdapter,
    "shufflemtm": ShuffleMTMAdapter,
    "tsjepa": TSJEPAAdapter,
}


def build_adapter(
    model_name: str,
    num_channels: int,
    context_len: int = 128,
    config: Optional[Dict[str, Any]] = None,
    seed: int = 42,
) -> SSLAdapter:
    if model_name not in ADAPTER_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(ADAPTER_REGISTRY)}")
    return ADAPTER_REGISTRY[model_name](
        num_channels=num_channels,
        context_len=context_len,
        config=config,
        seed=seed,
    )


__all__ = [
    "ADAPTER_REGISTRY",
    "DynaStateAdapter",
    "SSLAdapter",
    "ShuffleMTMAdapter",
    "TFCAdapter",
    "TS2VecAdapter",
    "TSJEPAAdapter",
    "build_adapter",
]
