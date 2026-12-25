"""Zero-retrain readout refresh for DynaState-JEPA v2.2 (lean 980-D global_repr).

Re-evaluates ONLY the readout-dependent tracks from saved v2.2 checkpoints (weights unchanged!):
  1. LTSF-6: Track A (OOD_var, s_slow, Eff.Rank), Track C (Blackout 30/50%), Track D-1 & D-2
     (keeps pretrain & Track B-1/B-2 h_out forecasting bit-exact!).
  2. UEA-10: Frozen LP, Equal-Readout Pure Neural LP, and Phase-2 E2E FT from saved checkpoints.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarking.adapters import build_adapter
from benchmarking.data_classification import UEA_10_DATASETS, load_uea_dataset
from benchmarking.evaluators import evaluate_track_a
from benchmarking.run_classification_benchmark import (
    _compute_raw_scale_summary,
    _eval_finetune_classification,
    _eval_linear_probe,
    _extract_global_features,
    _render_cls_markdown,
)
from benchmarking.run_sota_benchmark import generate_reports, save_json_atomic
from benchmarking.seeding import seed_everything
from benchmarking.world_model_moat import (
    evaluate_track_c_blackout,
    evaluate_track_d_graph_recovery,
    evaluate_track_d_relational_anomaly,
)


def refresh_ltsf(device: torch.device, seed: int = 42) -> None:
    cfg = yaml.safe_load((ROOT / "benchmarking" / "configs" / "sota_v8.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / "benchmarking" / "results_v8_ltsf"
    all_results: Dict[str, Any] = json.loads((out_dir / "sota_results.json").read_text(encoding="utf-8"))
    datasets = list(cfg["datasets"])
    horizons = [int(h) for h in cfg["horizons"]]
    batch_size = int(cfg["training"]["batch_size"])
    context_len = int(cfg["context_len"])
    all_models = list(cfg["ssl_models"]) + ["dlinear", "revin_dlinear"]

    for ds in datasets:
        ckpt_path = out_dir / "checkpoints" / f"{ds}__dynastate_v2_2.pt"
        run_path = out_dir / "runs" / f"{ds}__dynastate_v2_2.json"
        if not ckpt_path.exists() or not run_path.exists():
            print(f"  [WARN] Missing LTSF ckpt/run for {ds}", flush=True)
            continue
        t0 = time.perf_counter()
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        adapter = build_adapter(
            "dynastate_v2_2",
            num_channels=int(x_train.shape[2]),
            context_len=int(x_train.shape[1]),
            config=dict(blob["model_cfg"]),
            seed=seed,
        )
        adapter.restore_weights(blob["state_dict"])
        adapter.to(device).eval()

        entry = json.loads(run_path.read_text(encoding="utf-8"))
        seed_everything(seed + 1)
        entry["track_a"] = evaluate_track_a(
            adapter, ds, device, context_len=context_len, batch_size=batch_size, seed=seed, quick=False
        )
        seed_everything(seed + 3)
        entry["track_c"] = evaluate_track_c_blackout(
            adapter, ds, device, context_len=context_len, batch_size=batch_size, seed=seed, quick=False
        )
        track_d: Dict[str, Any] = {}
        if ds in ("weather", "synthetic"):
            track_d["anomaly"] = evaluate_track_d_relational_anomaly(
                adapter, ds, device, context_len=context_len, batch_size=batch_size, seed=seed, quick=False
            )
        if ds == "synthetic":
            track_d["graph_recovery"] = evaluate_track_d_graph_recovery(
                adapter, device, context_len=context_len, seed=seed, quick=False
            )
        entry["track_d"] = track_d

        save_json_atomic(run_path, entry)
        all_results.setdefault(ds, {})["dynastate_v2_2"] = entry
        print(
            f"  [REFRESH LTSF] {ds:12s} in {time.perf_counter()-t0:.1f}s | "
            f"OOD={entry['track_a']['ood_var_r2']:+.4f} | "
            f"Blk50={entry['track_c']['blackout_50pct']['r2']:+.4f} | "
            f"Rank={entry['track_a']['global_effective_rank']:.1f}",
            flush=True,
        )
        del adapter
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    save_json_atomic(out_dir / "sota_results.json", all_results)
    generate_reports(all_results, datasets, all_models, horizons, out_dir, True)
    print("[REFRESH LTSF] COMPLETE", flush=True)


def refresh_uea(device: torch.device, seed: int = 42) -> None:
    cfg = yaml.safe_load((ROOT / "benchmarking" / "configs" / "classification_v8.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / "benchmarking" / "results_v8_cls"
    all_results: Dict[str, Any] = json.loads((out_dir / "cls_results.json").read_text(encoding="utf-8"))
    datasets = list(cfg["datasets"])
    models = list(cfg["ssl_models"])
    tr_cfg = cfg["training"]
    batch_size = int(tr_cfg["batch_size"])
    freeze_epochs = int(tr_cfg["freeze_epochs"])
    finetune_epochs = int(tr_cfg["finetune_epochs"])
    lr = float(tr_cfg["lr"])

    for ds in datasets:
        ckpt_path = out_dir / "checkpoints" / f"{ds}__dynastate_v2_2.pt"
        run_path = out_dir / "runs" / f"{ds}__dynastate_v2_2.json"
        if not ckpt_path.exists() or not run_path.exists():
            print(f"  [WARN] Missing UEA ckpt/run for {ds}", flush=True)
            continue
        t0 = time.perf_counter()
        data = load_uea_dataset(ds)
        x_train, y_train = data["x_train"], data["y_train"]
        x_test, y_test = data["x_test"], data["y_test"]
        num_classes = int(data["num_classes"])

        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        adapter = build_adapter(
            "dynastate_v2_2",
            num_channels=int(x_train.shape[2]),
            context_len=int(x_train.shape[1]),
            config=dict(blob["model_cfg"]),
            seed=seed,
        )
        adapter.restore_weights(blob["state_dict"])
        adapter.to(device).eval()

        tr_feat = _extract_global_features(adapter, x_train, device, batch_size=batch_size)
        te_feat = _extract_global_features(adapter, x_test, device, batch_size=batch_size)
        seed_everything(seed + 1)
        lp_res = _eval_linear_probe(tr_feat, y_train, te_feat, y_test, seed=seed)
        lp_pure = _eval_linear_probe(tr_feat[:, :-4], y_train, te_feat[:, :-4], y_test, seed=seed)
        seed_everything(seed + 2)
        ft_res = _eval_finetune_classification(
            adapter,
            x_train,
            y_train,
            x_test,
            y_test,
            num_classes,
            device,
            freeze_epochs=freeze_epochs,
            finetune_epochs=finetune_epochs,
            batch_size=batch_size,
            lr=lr,
            seed=seed + 2,
        )
        record = json.loads(run_path.read_text(encoding="utf-8"))
        record["linear_probe"] = lp_res
        record["linear_probe_equal_scale"] = lp_res
        record["linear_probe_pure_neural"] = lp_pure
        record["finetune"] = ft_res
        run_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        all_results["runs"][f"{ds}__dynastate_v2_2"] = record
        print(
            f"  [REFRESH UEA] {ds:20s} in {time.perf_counter()-t0:.1f}s | "
            f"LP={lp_res['accuracy']*100:.2f}% | PN={lp_pure['accuracy']*100:.2f}% | "
            f"FT={ft_res['accuracy']*100:.2f}%",
            flush=True,
        )
        del adapter
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_dir / "cls_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (out_dir / "cls_summary.md").write_text(_render_cls_markdown(all_results, datasets, models), encoding="utf-8")
    print("[REFRESH UEA] COMPLETE", flush=True)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--uea-only", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.uea_only:
        refresh_ltsf(device, seed=42)
    refresh_uea(device, seed=42)


if __name__ == "__main__":
    main()
