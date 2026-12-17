"""Unit and integration tests for the Top-Venue LTSF-Aligned SOTA benchmarking suite (v2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
for _p in (_PROJECT_ROOT / "src", _PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pytest
import torch

from benchmarking.adapters import ADAPTER_REGISTRY, build_adapter
from benchmarking.data import build_dataset, get_ood_channel_split, ltsf_split_bounds
from benchmarking.run_sota_benchmark import main as run_benchmark_main


ALL_SSL_MODELS = list(ADAPTER_REGISTRY.keys())


def test_etth_12_4_4_split_bounds() -> None:
    lo_tr, hi_tr, train_hi = ltsf_split_bounds(17420, "train", 336, split_mode="etth")
    lo_va, hi_va, _ = ltsf_split_bounds(17420, "val", 336, split_mode="etth")
    lo_te, hi_te, _ = ltsf_split_bounds(17420, "test", 336, split_mode="etth")
    assert (lo_tr, hi_tr, train_hi) == (0, 8640, 8640)
    assert (lo_va, hi_va) == (8640 - 336, 11520)
    assert (lo_te, hi_te) == (11520 - 336, 14400)


@pytest.mark.parametrize("model_name", ALL_SSL_MODELS)
def test_adapter_pretrain_and_encode_shapes_l336_cpu(model_name: str) -> None:
    torch.manual_seed(0)
    b, l, c = 3, 336, 7
    x = torch.randn(b, l, c)
    adapter = build_adapter(model_name, num_channels=c, context_len=l, seed=42)
    adapter.to(torch.device("cpu"))

    loader = [(x, torch.zeros(b, 1, c))]
    metrics = adapter.pretrain(loader, None, steps=2, device=torch.device("cpu"))
    assert torch.isfinite(torch.tensor(metrics["final_loss"]))
    assert metrics["num_params"] > 0

    # Differentiable encode_for_forecast (Flatten-Patch for per_channel models)
    feat, (mean, std) = adapter.encode_for_forecast(x)
    assert torch.isfinite(feat).all()
    assert mean.shape == (b, 1, c) and std.shape == (b, 1, c)
    if adapter.forecast_mode == "per_channel":
        assert feat.shape[:2] == (b, c)
        assert feat.size(-1) >= 28 * 128  # full flattened patch phase preserved!
    else:
        assert feat.shape[0] == b


@pytest.mark.parametrize("model_name", ALL_SSL_MODELS)
def test_ood_zero_leakage(model_name: str) -> None:
    torch.manual_seed(1)
    b, l, c = 3, 336, 8
    x1 = torch.randn(b, l, c)
    x2 = x1.clone()
    visible_idx, hidden_idx = get_ood_channel_split(c, holdout_frac=0.25, seed=42)
    x2[:, :, hidden_idx] += 50.0

    adapter = build_adapter(model_name, num_channels=c, context_len=l, seed=42)
    adapter.to(torch.device("cpu")).eval()
    g1 = adapter.encode(x1, visible_idx=visible_idx)["global_repr"]
    g2 = adapter.encode(x2, visible_idx=visible_idx)["global_repr"]
    assert torch.allclose(g1, g2, atol=1e-5), f"{model_name} leaked hidden channel information!"


@pytest.mark.parametrize("model_name", ALL_SSL_MODELS)
def test_high_channel_chunking_safety(model_name: str) -> None:
    torch.manual_seed(2)
    b, l, c = 2, 336, 100
    x = torch.randn(b, l, c)
    adapter = build_adapter(
        model_name,
        num_channels=c,
        context_len=l,
        config={"max_train_channels": 16, "chunk_size": 32},
        seed=42,
    )
    metrics = adapter.pretrain([(x, torch.zeros(b, 1, c))], None, steps=1, device=torch.device("cpu"))
    assert torch.isfinite(torch.tensor(metrics["final_loss"]))
    out = adapter.encode(x, visible_idx=None)
    assert torch.isfinite(out["global_repr"]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
@pytest.mark.parametrize("model_name", ALL_SSL_MODELS)
def test_adapter_cuda_fp16_pretrain_and_finetune_grad(model_name: str) -> None:
    torch.manual_seed(3)
    device = torch.device("cuda")
    b, l, c = 4, 336, 7
    x = torch.randn(b, l, c)
    adapter = build_adapter(model_name, num_channels=c, context_len=l, seed=42)
    metrics = adapter.pretrain([(x, torch.zeros(b, 1, c))], None, steps=2, device=device)
    assert torch.isfinite(torch.tensor(metrics["final_loss"]))
    assert metrics["peak_vram_mb"] > 0.0

    # Verify differentiable fine-tuning backward pass works on CUDA
    adapter.train_mode()
    feat, _ = adapter.encode_for_forecast(x.to(device))
    feat.square().mean().backward()
    grads = [p.grad for p in adapter.backbone_parameters() if p.grad is not None]
    assert len(grads) > 0


def test_runner_quick_dual_protocol_and_resume(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench_v2_out"
    device_arg = "cuda" if torch.cuda.is_available() else "cpu"
    res1 = run_benchmark_main(
        [
            "--quick",
            "--device",
            device_arg,
            "--datasets",
            "ETTh1",
            "--models",
            "dynastate_v1_3,ts2vec,tfc,shufflemtm,tsjepa",
            "--horizons",
            "96,192",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert (out_dir / "sota_results.json").exists()
    assert (out_dir / "sota_summary.md").exists()
    assert (out_dir / "sota_table.tex").exists()
    for m in ("dynastate_v1_3", "ts2vec", "tfc", "shufflemtm", "tsjepa", "dlinear"):
        assert "linear_probe" in res1["ETTh1"][m]["track_b"]
        assert "finetune" in res1["ETTh1"][m]["track_b"]
        assert "96" in res1["ETTh1"][m]["track_b"]["linear_probe"]
        assert "192" in res1["ETTh1"][m]["track_b"]["finetune"]

    res2 = run_benchmark_main(
        [
            "--quick",
            "--resume",
            "--device",
            device_arg,
            "--datasets",
            "ETTh1",
            "--models",
            "dynastate_v1_3,ts2vec,tfc,shufflemtm,tsjepa",
            "--horizons",
            "96,192",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert json.dumps(res1, sort_keys=True) == json.dumps(res2, sort_keys=True)
