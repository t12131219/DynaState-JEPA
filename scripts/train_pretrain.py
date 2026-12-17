#!/usr/bin/env python3
"""Train a single pretraining configuration."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dynastate_jepa.experiment import evaluate, load_config, save_json, setup_runtime, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/synthetic_mvp.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results/pretrain.pt")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    config, device = load_config(args.config), setup_runtime(args.device)
    model, report = train(config, device, args.quick, lambda row: print(
        f"Epoch {row['epoch']} validation prediction loss {row['val']['pred_loss']:.5f}", flush=True))
    report.update(evaluate(model, config, device, args.quick))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "model": model.state_dict()}, args.output)
    save_json(args.output.with_suffix(".json"), report)


if __name__ == "__main__":
    main()
