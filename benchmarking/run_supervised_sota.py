"""B3.2: Supervised SOTA Reference Anchors (PatchTST ICLR'23 & iTransformer ICLR'24) under Protocol v8.

Evaluates supervised PatchTSTSup and iTransformerSup under the EXACT same Protocol v8
training & evaluation budget as DLinear / SSL end-to-end fine-tuning:
  - L=336, H in {96, 192, 336, 720}
  - 15 epochs, max_steps_per_epoch=200, patience=4, val_max_windows=1024
  - stride=1 FULL test split evaluation (zero subsampling)
  - Per-(dataset, model) fresh seed lock for complete order independence
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarking.data import build_dataset
from benchmarking.evaluators import _get_batch_sizes, _unpack_batch
from benchmarking.seeding import seed_everything
from dynastate_jepa.eval.downstream import PatchTSTSup, iTransformerSup


SUP_MODEL_BUILDERS = {
    "patchtst_sup": lambda seq_len, h, c: PatchTSTSup(seq_len, h, c, patch_len=12, d_model=128, n_heads=4, e_layers=3, d_ff=256),
    "itransformer_sup": lambda seq_len, h, c: iTransformerSup(seq_len, h, c, d_model=128, n_heads=4, e_layers=3, d_ff=256),
}


def evaluate_supervised_sota(
    model_name: str,
    dataset_name: str,
    horizons: Sequence[int],
    device: torch.device,
    *,
    context_len: int = 336,
    epochs: int = 15,
    batch_size: int = 64,
    max_steps_per_epoch: int = 200,
    lr: float = 1e-3,
    patience: int = 4,
    val_max_windows: int = 1024,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, Any]:
    max_h = max(horizons)
    train_ds = build_dataset(dataset_name, "train", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=64 if quick else None)
    val_ds = build_dataset(dataset_name, "val", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else val_max_windows)
    test_ds = build_dataset(dataset_name, "test", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else None)

    num_channels = int(train_ds[0][0].size(-1))
    bs = _get_batch_sizes(num_channels, batch_size, quick, finetune=True)
    tr_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(seed))
    va_loader = DataLoader(val_ds, batch_size=bs, shuffle=False)
    te_loader = DataLoader(test_ds, batch_size=bs, shuffle=False)

    use_amp = device.type == "cuda"
    eff_epochs = 2 if quick else epochs
    eff_steps = 4 if quick else max_steps_per_epoch
    results: Dict[str, Dict[str, float]] = {}
    num_params = 0

    for h in horizons:
        torch.manual_seed(seed + int(h))
        model = SUP_MODEL_BUILDERS[model_name](context_len, int(h), num_channels).to(device)
        num_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_epochs), eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler(device.type, init_scale=1024.0, enabled=use_amp)

        best_val = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0

        for _ in range(eff_epochs):
            model.train()
            for step, batch in enumerate(tr_loader):
                if step >= eff_steps:
                    break
                x, y = _unpack_batch(batch)
                x = x.to(device, non_blocking=True)
                y = y[:, :h, :].to(device, non_blocking=True, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    pred = model(x)
                    loss = F.mse_loss(pred.float(), y)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            model.eval()
            v_sq, v_cnt = 0.0, 0
            with torch.no_grad():
                for batch in va_loader:
                    x, y = _unpack_batch(batch)
                    x = x.to(device, non_blocking=True)
                    y = y[:, :h, :].to(device, non_blocking=True, dtype=torch.float32)
                    with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                        pred = model(x)
                    err = pred.float() - y
                    v_sq += float(err.square().sum().item())
                    v_cnt += int(err.numel())
            val_mse = v_sq / max(1, v_cnt)
            if val_mse < best_val - 1e-6:
                best_val = val_mse
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        sq_sum, abs_sum, cnt = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in te_loader:
                x, y = _unpack_batch(batch)
                x = x.to(device, non_blocking=True)
                y = y[:, :h, :].to(device, non_blocking=True, dtype=torch.float32)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    pred = model(x)
                err = pred.float() - y
                sq_sum += float(err.square().sum().item())
                abs_sum += float(err.abs().sum().item())
                cnt += int(err.numel())
        results[str(h)] = {"mse": sq_sum / max(1, cnt), "mae": abs_sum / max(1, cnt)}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "dataset": dataset_name,
        "model": model_name,
        "num_channels": num_channels,
        "context_len": context_len,
        "num_params": num_params,
        "track_b": {"linear_probe": results, "finetune": {}},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="B3.2 Supervised SOTA Reference Runner (PatchTST & iTransformer)")
    parser.add_argument("--datasets", type=str, default="weather,ETTh1,ETTh2,electricity,traffic,synthetic")
    parser.add_argument("--models", type=str, default="patchtst_sup,itransformer_sup")
    parser.add_argument("--horizons", type=str, default="96,192,336,720")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarking" / "results_v8_sup_sota")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    horizons = [int(h.strip()) for h in args.horizons.split(",") if h.strip()]
    device = torch.device(args.device)
    out_dir: Path = args.output_dir
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    all_results: Dict[str, Dict[str, Any]] = {}
    t_all = time.perf_counter()

    for ds in datasets:
        all_results[ds] = {}
        for m in models:
            run_file = runs_dir / f"{ds}__{m}.json"
            if args.resume and run_file.exists():
                all_results[ds][m] = json.loads(run_file.read_text(encoding="utf-8"))
                print(f"  [RESUME] {ds} / {m}", flush=True)
                continue
            seed_everything(args.seed)
            print(f"  [RUN] {ds} / {m} (L=336, horizons={horizons})", flush=True)
            t0 = time.perf_counter()
            res = evaluate_supervised_sota(
                m, ds, horizons, device,
                context_len=336, epochs=15, batch_size=64, max_steps_per_epoch=200,
                lr=1e-3, patience=4, val_max_windows=1024, seed=args.seed, quick=args.quick,
            )
            res["elapsed_seconds"] = time.perf_counter() - t0
            run_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
            all_results[ds][m] = res
            lp = res["track_b"]["linear_probe"]
            avg_mse = float(np.mean([lp[str(h)]["mse"] for h in horizons]))
            print(
                f"  [DONE] {ds} / {m} in {res['elapsed_seconds']:.1f}s | Avg={avg_mse:.4f} | "
                + ", ".join(f"H={h}:{lp[str(h)]['mse']:.4f}" for h in horizons),
                flush=True,
            )
            gc.collect()

    (out_dir / "sup_sota_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    md = ["# Supervised SOTA Reference Anchors (Protocol v8, $L=336$, MSE ↓ / MAE ↓)", ""]
    md.append("| Dataset | H | PatchTST (Sup.) | iTransformer (Sup.) |")
    md.append("|---|---:|---:|---:|")
    for ds in datasets:
        for h in horizons:
            c1 = all_results[ds].get("patchtst_sup", {}).get("track_b", {}).get("linear_probe", {}).get(str(h))
            c2 = all_results[ds].get("itransformer_sup", {}).get("track_b", {}).get("linear_probe", {}).get(str(h))
            s1 = f"{c1['mse']:.4f} / {c1['mae']:.4f}" if c1 else "—"
            s2 = f"{c2['mse']:.4f} / {c2['mae']:.4f}" if c2 else "—"
            md.append(f"| {ds} | {h} | {s1} | {s2} |")
    (out_dir / "sup_sota_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[B3.2 SUP SOTA] ALL COMPLETE in {time.perf_counter() - t_all:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
