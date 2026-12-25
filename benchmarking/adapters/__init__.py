"""Adapter registry for SOTA time-series SSL benchmarking."""

from __future__ import annotations

from typing import Any, Dict, Optional, Type

from .base import SSLAdapter
from .dynastate_adapter import (DynaStateAdapter, DynaStateV14Adapter, DynaStateV15Adapter,
                                DynaStateV16Adapter, DynaStateV17Adapter, DynaStateV18Adapter,
                                DynaStateV19Adapter, DynaStateV20Adapter, DynaStateV21Adapter,
                                DynaStateV21RandomAdapter, DynaStateV22Adapter,
                                DynaStateV22RandomAdapter)
from .shufflemtm_adapter import ShuffleMTMAdapter
from .tfc_adapter import TFCAdapter
from .timesiam_adapter import TimeSiamAdapter
from .ts2vec_adapter import TS2VecAdapter
from .tsjepa_adapter import TSJEPAAdapter, TSJEPARandomAdapter

ADAPTER_REGISTRY: Dict[str, Type[SSLAdapter]] = {
    "dynastate_v1_3": DynaStateAdapter,
    "dynastate_v1_4": DynaStateV14Adapter,
    "dynastate_v1_5": DynaStateV15Adapter,
    "dynastate_v1_6": DynaStateV16Adapter,
    "dynastate_v1_7": DynaStateV17Adapter,
    "dynastate_v1_8": DynaStateV18Adapter,
    "dynastate_v1_9": DynaStateV19Adapter,
    "dynastate_v2_0": DynaStateV20Adapter,
    "dynastate_v2_1": DynaStateV21Adapter,
    "dynastate_v2_1_random": DynaStateV21RandomAdapter,
    "dynastate_v2_2": DynaStateV22Adapter,
    "dynastate_v2_2_random": DynaStateV22RandomAdapter,
    "ts2vec": TS2VecAdapter,
    "tfc": TFCAdapter,
    "shufflemtm": ShuffleMTMAdapter,
    "timesiam": TimeSiamAdapter,
    "tsjepa": TSJEPAAdapter,
    "tsjepa_random": TSJEPARandomAdapter,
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
    "DynaStateV16Adapter",
    "DynaStateV17Adapter",
    "DynaStateV18Adapter",
    "DynaStateV19Adapter",
    "DynaStateV20Adapter",
    "DynaStateV21Adapter",
    "DynaStateV21RandomAdapter",
    "DynaStateV22Adapter",
    "DynaStateV22RandomAdapter",
    "SSLAdapter",
    "ShuffleMTMAdapter",
    "TFCAdapter",
    "TimeSiamAdapter",
    "TS2VecAdapter",
    "TSJEPAAdapter",
    "TSJEPARandomAdapter",
    "build_adapter",
]
