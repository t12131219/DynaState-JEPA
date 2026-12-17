"""Configuration, deterministic training, and experiment orchestration."""

import json
import math
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from .data.csv_dataset import MultivariateCSVDataset, make_loader
from .data.synthetic import SyntheticLagRegimeDataset
from .eval.diagnostics import dashboard
from .eval.downstream import evaluate_forecasting, evaluate_ood, evaluate_state
from .models.baselines import build_model


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def setup_runtime(device):
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available()
                          else "cpu" if device == "auto" else device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return device


def dataset(config, split, *, forecasting=False, quick=False, evaluation=False):
    seq_len = config["model"]["seq_len"]
    stride = config.get("eval_stride", 8) if evaluation or forecasting else 1
    name = config["dataset"]
    if name == "synthetic":
        data = SyntheticLagRegimeDataset(config.get("length", 12000), seq_len=seq_len,
                                        split=split, stride=stride, seed=config.get("seed", 42))
    else:
        data = MultivariateCSVDataset(name, seq_len, config.get("pred_len", 24) if forecasting else 0,
                                     split, stride, config.get("sequential_batch", False))
    if quick and (split != "train" or evaluation or forecasting):
        return spread_windows(data, 20)
    return data


def spread_windows(data, count):
    count = min(count, len(data))
    return Subset(data, [i * (len(data) - 1) // max(1, count - 1) for i in range(count)])


def _anneal(start, end, progress):
    return end + (start - end) * (1 + math.cos(math.pi * progress)) / 2


def train(config, device, quick=False, progress=None, *, epochs=None):
    torch.manual_seed(config.get("seed", 42))
    variant = config.get("variant", "dynastate_mvp")
    model = build_model(variant, **config["model"]).to(device)
    training = dataset(config, "train", quick=quick)
    loader = make_loader(training, min(4, config["batch_size"]) if quick else config["batch_size"],
                         config.get("sequential_batch", False), config.get("seed", 42))
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config.get("lr", .001))
    if epochs is None:
        epochs = 1 if quick else config.get("epochs", 5)
    steps = min(len(loader), 2 if quick else config.get("steps_per_epoch", len(loader)))
    base_sig = model.sig_weight
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, init_scale=1024., enabled=amp)
    history = []
    probe_train = spread_windows(dataset(config, "train", evaluation=True, quick=quick), 128)
    probe_val = spread_windows(dataset(config, "val", evaluation=True, quick=quick), 128)
    high_channels = probe_val[0][0].size(-1) > 100
    diag_batch = min(len(probe_val), 4 if quick or high_channels else 16)
    val_x, val_meta = next(iter(DataLoader(spread_windows(probe_val, diag_batch),
                                          batch_size=diag_batch)))
    val_x = val_x.to(device)
    if amp:
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(epochs):
        model.train()
        totals = {}
        for step, (x, _) in enumerate(loader):
            if step == steps:
                break
            global_step = epoch * steps + step
            fraction = global_step / max(1, epochs * steps - 1)
            eff_sig = base_sig * min(1., (global_step + 1) / max(1, steps))
            tau = _anneal(1., .1, fraction)
            rec = _anneal(.5, .05, fraction)
            ema = _anneal(.996, .9999, fraction)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                losses, _ = model.forward_pretrain(x.to(device), tau_s=tau, rec_weight=rec,
                                                   return_graph=False, sig_weight=eff_sig)
            if not all(torch.isfinite(value) for value in losses.values()):
                raise FloatingPointError(f"{variant} produced non-finite loss at epoch {epoch + 1}, step {step + 1}")
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=not amp)
            old_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                model.update_ema(ema)
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.) + value.detach().item() / steps
        model.eval()
        # Fork RNG so validation has a fixed mask protocol and cannot affect the next epoch.
        with torch.random.fork_rng(devices=[device] if amp else []):
            torch.manual_seed(config.get("seed", 42) + 1)
            with torch.no_grad():
                val_losses, _ = model.forward_pretrain(val_x, tau_s=.1,
                                                       rec_weight=rec, return_graph=False)
        if not all(torch.isfinite(value) for value in val_losses.values()):
            raise FloatingPointError(f"{variant} produced non-finite validation loss")
        ood = evaluate_ood(model, probe_train, probe_val, device, 4 if quick or high_channels else 32,
                           config.get("seed", 42))
        metrics = dashboard(model, val_x, val_losses["pred_loss"],
                            val_meta if config["dataset"] == "synthetic" else None, ood["r2"])
        history.append({"epoch": epoch + 1, "train": totals,
                        "val": {key: value.item() for key, value in val_losses.items()},
                        "diagnostics": metrics})
        if progress:
            progress(history[-1])
    return model, {"history": history,
                   "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if amp else None}


def evaluate(model, config, device, quick=False, *, state=True, forecast=False):
    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    kwargs = dict(device=device, batch_size=4 if quick else min(32, config["batch_size"]),
                  epochs=1 if quick else config.get("probe_epochs", 12), seed=seed)
    result = {}
    if state:
        tr, te = (dataset(config, split, evaluation=True, quick=quick) for split in ("train", "test"))
        if config["dataset"] == "synthetic":
            result["track_a"] = evaluate_state(model, tr, te, **kwargs)
        else:
            result["track_a"] = {"ood_var": evaluate_ood(model, tr, te, device,
                                                       kwargs["batch_size"], seed)}
    if forecast:
        tr, te = (dataset(config, split, forecasting=True, quick=quick) for split in ("train", "test"))
        result["track_b"] = evaluate_forecasting(model, tr, te, **kwargs)
    return result


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
