#!/usr/bin/env python3
"""Measure forward/backward of matched-width sparse and dense attention blocks."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dynastate_jepa.experiment import save_json, setup_runtime
from dynastate_jepa.models.lag_graph import SparseLagGraphAttention


CHANNELS = (12, 21, 64, 128, 321, 862)
SEQ_LEN, PATCH_LEN, WIDTH, TOP_K, LAG_WINDOW = 128, 8, 128, 8, 3


class DenseSpatiotemporalAttention(nn.Module):
    """Full attention over all channel-patch tokens with an explicit pairwise lag bias."""

    def __init__(self, width, patches):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width, bias=False)
        self.lag_bias = nn.Parameter(torch.zeros(2 * patches - 1))

    def forward(self, tokens):
        _, channels, patches, width = tokens.shape
        q, k, v = self.qkv(self.norm(tokens.flatten(1, 2))).chunk(3, dim=-1)
        times = torch.arange(patches, device=tokens.device).repeat(channels)
        offset = times[None, :] - times[:, None]
        logits = (q @ k.transpose(-2, -1)) * width**-.5
        logits = logits + self.lag_bias[offset + patches - 1].to(logits.dtype)
        weights = logits.masked_fill(offset > 0, -torch.inf).softmax(dim=-1)
        return tokens + self.output(weights @ v).reshape_as(tokens)


def measure(method, channels, batch_size, device, quick):
    patches = SEQ_LEN // PATCH_LEN
    cuda = device.type == "cuda"
    torch.manual_seed(42)
    try:
        if method == "sparse":
            block = SparseLagGraphAttention(WIDTH, SEQ_LEN, TOP_K, LAG_WINDOW).to(device)
            raw = torch.randn(batch_size, SEQ_LEN, channels, device=device)
        else:
            block = DenseSpatiotemporalAttention(WIDTH, patches).to(device)
        tokens = torch.randn(batch_size, channels, patches, WIDTH, device=device, requires_grad=True)

        def step():
            block.zero_grad(set_to_none=True)
            tokens.grad = None
            with torch.autocast(device.type, dtype=torch.float16, enabled=cuda):
                output = block(tokens, raw, return_dense=False)[0] if method == "sparse" else block(tokens)
            output.float().square().mean().backward()

        step()
        block.zero_grad(set_to_none=True)
        tokens.grad = None
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        iterations = 1 if quick else 3
        start = perf_counter()
        for _ in range(iterations):
            step()
        if cuda:
            torch.cuda.synchronize(device)
        latency = (perf_counter() - start) * 1000 / iterations
        peak = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
        return {"step_ms": latency, "peak_cuda_allocated_mib": peak}
    except torch.cuda.OutOfMemoryError:
        return {"step_ms": "OOM", "peak_cuda_allocated_mib": "OOM"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--quick", action="store_true", help="measure C=12 and 21 at batch size 1")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results_v1_2")
    args = parser.parse_args()
    device = setup_runtime(args.device)
    if device.type == "cpu" and not args.quick:
        parser.error("the full VRAM benchmark requires CUDA. Use --quick for a CPU smoke run.")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --quick --device cpu for a CPU smoke run.")
    channels, batch_size = (CHANNELS[:2], 1) if args.quick else (CHANNELS, 8)
    rows = []
    for count in channels:
        for method in ("sparse", "dense"):
            row = {"channels": count, "method": method,
                   **measure(method, count, batch_size, device, args.quick)}
            rows.append(row)
            print(row, flush=True)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()

    metadata = dict(device=str(device), quick=args.quick, batch_size=batch_size,
                    seq_len=SEQ_LEN, patch_len=PATCH_LEN, patches=SEQ_LEN // PATCH_LEN,
                    d_model=WIDTH, top_k=TOP_K, lag_window=LAG_WINDOW)
    table = ["# DynaState-JEPA v1.2 attention scalability", "",
             f"Forward and backward on `{device}` with B={batch_size}, P={metadata['patches']}, "
             f"width={WIDTH}, k={TOP_K}, and W={LAG_WINDOW}.",
             "CUDA uses FP16 autocast. The benchmark reports allocated CUDA memory in MiB.", "",
             "| Channels | Attention | Step (ms) | Peak CUDA (MiB) |",
             "|---:|---|---:|---:|"]
    labels = {"sparse": "DynaState-JEPA sparse lag graph", "dense": "Dense spatiotemporal"}
    for row in rows:
        latency, peak = row["step_ms"], row["peak_cuda_allocated_mib"]
        elapsed = f"{latency:.2f}" if isinstance(latency, float) else latency
        memory = f"{peak:.2f}" if isinstance(peak, float) else peak or "N/A"
        table.append(f"| {row['channels']} | {labels[row['method']]} | {elapsed} | {memory} |")
    save_json(args.output_dir / "scalability.json", dict(**metadata, rows=rows))
    (args.output_dir / "scalability.md").write_text("\n".join(table) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
