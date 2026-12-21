"""Verify per-(dataset, model) seed isolation across all 3 benchmark runners."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarking import run_sota_benchmark
from benchmarking.seeding import make_generator, seed_everything


def test_seed_everything_and_generator_reproducible():
    import random
    import numpy as np
    import torch

    seed_everything(42)
    a = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    g1 = torch.randperm(16, generator=make_generator(42)).tolist()

    # Mutate global RNGs arbitrarily
    for _ in range(100):
        random.random()
        np.random.rand(10)
        torch.randn(10)

    seed_everything(42)
    b = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    g2 = torch.randperm(16, generator=make_generator(42)).tolist()

    assert a == b
    assert g1 == g2


def test_ltsf_runner_order_independent_for_baseline(tmp_path: Path):
    """ShuffleMTM must yield identical metrics whether run alone or after another model."""
    out_alone = tmp_path / "alone"
    out_after = tmp_path / "after"

    run_sota_benchmark.main([
        "--config", str(ROOT / "benchmarking/configs/sota_benchmark_v4_v18.yaml"),
        "--device", "cpu",
        "--datasets", "synthetic",
        "--models", "shufflemtm",
        "--horizons", "96",
        "--output-dir", str(out_alone),
        "--quick",
        "--no-dlinear",
        "--no-finetune",
        "--no-moat",
    ])
    run_sota_benchmark.main([
        "--config", str(ROOT / "benchmarking/configs/sota_benchmark_v4_v18.yaml"),
        "--device", "cpu",
        "--datasets", "synthetic",
        "--models", "dynastate_v1_8,shufflemtm",
        "--horizons", "96",
        "--output-dir", str(out_after),
        "--quick",
        "--no-dlinear",
        "--no-finetune",
        "--no-moat",
    ])

    r_alone = json.loads((out_alone / "runs/synthetic__shufflemtm.json").read_text(encoding="utf-8"))
    r_after = json.loads((out_after / "runs/synthetic__shufflemtm.json").read_text(encoding="utf-8"))

    assert r_alone["pretrain"]["final_loss"] == pytest.approx(r_after["pretrain"]["final_loss"], rel=0, abs=1e-6)
    assert r_alone["track_b"]["linear_probe"]["96"]["mse"] == pytest.approx(
        r_after["track_b"]["linear_probe"]["96"]["mse"], rel=0, abs=1e-6
    )
