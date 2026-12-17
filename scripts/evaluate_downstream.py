#!/usr/bin/env python3
"""Evaluate a trained checkpoint with frozen downstream readouts."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dynastate_jepa.experiment import evaluate, save_json, setup_runtime
from dynastate_jepa.models.baselines import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--track", choices=("a", "b", "both"), default="both")
    parser.add_argument("--pred-len", type=int)
    parser.add_argument("--dataset", choices=("synthetic", "weather.csv", "ETTh1.csv", "ETTh2.csv",
                                             "exchange_rate.csv", "electricity.csv", "traffic.csv"))
    parser.add_argument("--output", type=Path, default=ROOT / "results/downstream.json")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if args.dataset:
        config["dataset"] = args.dataset
    if args.pred_len:
        config["pred_len"] = args.pred_len
    if args.track == "b" and config["dataset"] == "synthetic":
        parser.error("Track B requires a CSV dataset")
    device = setup_runtime(args.device)
    model_config = dict(config["model"])
    model_config.setdefault("legacy_pma", "encoder.pool.queries" in checkpoint["model"])
    if ("encoder.stage2.0.lag_bias" in checkpoint["model"]
            and "encoder.stage2.0.dist_scale" not in checkpoint["model"]):
        model_config.setdefault("causal_lag", False)
    if ("encoder.stage2.0.lag_bias" in checkpoint["model"]
            and "encoder.stage2.0.corr_scale" not in checkpoint["model"]):
        model_config.setdefault("use_innovation", False)
    model = build_model(config.get("variant", "dynastate_mvp"), **model_config).to(device)
    model.load_state_dict(checkpoint["model"])
    results = evaluate(model, config, device, args.quick, state=args.track != "b",
                       forecast=args.track != "a" and config["dataset"] != "synthetic")
    save_json(args.output, results)
    print(args.output)


if __name__ == "__main__":
    main()
