import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"))])
def test_quick_scalability_benchmark(device, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark_scalability.py"
    subprocess.run([sys.executable, str(script), "--quick", "--device", device,
                    "--output-dir", str(tmp_path)], check=True, capture_output=True, text=True,
                   timeout=120)
    report = json.loads((tmp_path / "scalability.json").read_text())
    assert report["device"] == device and report["quick"]
    rows = report["rows"]
    assert {(row["channels"], row["method"]) for row in rows} == {
        (12, "sparse"), (12, "dense"), (21, "sparse"), (21, "dense")}
    for row in rows:
        assert math.isfinite(row["step_ms"]) and row["step_ms"] > 0
        peak = row["peak_cuda_allocated_mib"]
        if device == "cuda":
            assert math.isfinite(peak) and peak > 0
        else:
            assert peak is None
    markdown = (tmp_path / "scalability.md").read_text()
    assert "Dense spatiotemporal" in markdown and "DynaState-JEPA sparse lag graph" in markdown
