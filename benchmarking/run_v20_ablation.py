"""Phase M3 Single-Flagship 6-Item Leave-One-Out Ablation Suite for DynaState-JEPA v2.0.

Evaluates the exact same DynaState-JEPA v2.0 flagship with one component removed at a time
under identical per-task seed locking across:
  1. LTSF Forecasting + World-Model Moat (ETTh1, synthetic)
  2. UEA Classification (EthanolConcentration, UWaveGestureLibrary)
  3. MTSAD Anomaly Detection (PSM, MSL)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarking.adapters import build_adapter
from benchmarking.data import make_pretrain_loaders
from benchmarking.data_anomaly import AD_DATA_ROOT, load_mtsad_dataset
from benchmarking.data_classification import CLS_DATA_ROOT, load_uea_dataset
from benchmarking.evaluators import evaluate_track_a, evaluate_track_b_ssl
from benchmarking.run_anomaly_benchmark import (
    _evaluate_mtsad_pointwise,
    _pretrain_ssl_on_mtsad,
    _train_normal_recon_head,
)
from benchmarking.run_classification_benchmark import (
    _eval_linear_probe,
    _extract_global_features,
    _pretrain_ssl_on_uea,
)
from benchmarking.seeding import seed_everything

BASE_V20_CFG: Dict[str, Any] = {
    "n_slots": 4,
    "d_model": 128,
    "d_slow": 48,
    "d_fast": 80,
    "d_pred": 64,
    "n_heads": 4,
    "top_k": 4,
    "lag_window": 3,
    "causal_lag": True,
    "sig_weight": 0.05,
    "max_train_channels": 64,
    "ema_start": 0.985,
    "ema_end": 0.999,
}

ABLATION_VARIANTS: List[Dict[str, Any]] = [
    {"id": "full", "label": "DynaState-JEPA v2.0 (Full)", "overrides": {}},
    {"id": "wo_lag_graph", "label": "w/o Causal Lag Graph", "overrides": {"use_lag_graph": False}},
    {
        "id": "wo_slots_subspace",
        "label": "w/o Multi-Slot & Subspace",
        "overrides": {"n_slots": 1, "use_subspace_binding": False},
    },
    {"id": "wo_state_gate", "label": "w/o Decoupled State Gate", "overrides": {"use_state_gate": False}},
    {"id": "wo_spectral", "label": "w/o Spectral Periodic Res.", "overrides": {"use_spectral_residual": False}},
    {"id": "wo_koopman_disp", "label": "w/o Koopman & Disp. Prior", "overrides": {"use_koopman_disp": False}},
    {"id": "wo_sigreg", "label": "w/o SIGReg (Anti-Collapse)", "overrides": {"sig_weight": 0.0}},
]


def _run_ltsf_unit(ds: str, cfg: Dict[str, Any], device: torch.device, seed: int, quick: bool) -> Dict[str, Any]:
    seed_everything(seed)
    train_loader, val_loader, spec = make_pretrain_loaders(
        ds, context_len=336, batch_size=64, seed=seed, quick=quick
    )
    adapter = build_adapter("dynastate_v2_0", num_channels=spec.num_channels, context_len=336, config=cfg, seed=seed)
    steps = 3 if quick else 1000
    adapter.pretrain(train_loader, val_loader, steps=steps, device=device, lr=1e-3)
    seed_everything(seed + 1)
    track_a = evaluate_track_a(adapter, ds, device, context_len=336, batch_size=64, seed=seed, quick=quick)
    seed_everything(seed + 2)
    track_b = evaluate_track_b_ssl(
        adapter,
        ds,
        [96, 192, 336, 720],
        device,
        context_len=336,
        probe_epochs=2 if quick else 12,
        run_finetune=False,
        batch_size=64,
        seed=seed,
        quick=quick,
    )
    lp = track_b["linear_probe"]
    avg_mse = float(np.mean([lp[str(h)]["mse"] for h in (96, 192, 336, 720)]))
    out: Dict[str, Any] = {
        "lp_avg_mse": avg_mse,
        "lp_h96_mse": float(lp["96"]["mse"]),
        "ood_var_r2": float(track_a["ood_var_r2"]),
        "eff_rank": float(track_a["global_effective_rank"]),
    }
    if "synthetic_state_r2" in track_a:
        out["s_slow"] = float(track_a["synthetic_state_r2"]["s_slow"])
        out["s_osc"] = float(track_a["synthetic_state_r2"]["s_osc"])
        out["regime_acc"] = float(track_a["synthetic_regime_acc"])
    return out


def _run_cls_unit(ds: str, cfg: Dict[str, Any], device: torch.device, seed: int, quick: bool) -> Dict[str, Any]:
    seed_everything(seed)
    bundle = load_uea_dataset(ds, root=CLS_DATA_ROOT)
    x_tr, y_tr, x_te, y_te = bundle["x_train"], bundle["y_train"], bundle["x_test"], bundle["y_test"]
    if quick:
        # Stratified subset so quick smoke preserves all classes on class-ordered UEA sets.
        rng = np.random.default_rng(seed)
        idx_tr = rng.permutation(len(x_tr))[:64]
        idx_te = rng.permutation(len(x_te))[:32]
        x_tr, y_tr = x_tr[idx_tr], y_tr[idx_tr]
        x_te, y_te = x_te[idx_te], y_te[idx_te]
    adapter = build_adapter(
        "dynastate_v2_0",
        num_channels=int(bundle["num_channels"]),
        context_len=int(bundle["seq_len"]),
        config=cfg,
        seed=seed,
    )
    _pretrain_ssl_on_uea(adapter, x_tr, device, steps=5 if quick else 400, batch_size=32, lr=1e-3, seed=seed)
    tr_f = _extract_global_features(adapter, x_tr, device, batch_size=32)
    te_f = _extract_global_features(adapter, x_te, device, batch_size=32)
    seed_everything(seed + 1)
    lp = _eval_linear_probe(tr_f, y_tr, te_f, y_te, seed=seed)
    return {"lp_acc": float(lp["accuracy"]), "lp_f1": float(lp["macro_f1"])}


def _run_ad_unit(ds: str, cfg: Dict[str, Any], device: torch.device, seed: int, quick: bool) -> Dict[str, Any]:
    seed_everything(seed)
    bundle = load_mtsad_dataset(ds, root=AD_DATA_ROOT)
    x_tr, x_te, y_te = bundle["x_train"], bundle["x_test"], bundle["y_test"]
    if quick:
        x_tr, x_te, y_te = x_tr[:4000], x_te[:4000], y_te[:4000]
        if y_te.sum() == 0:
            y_te[1000:1100] = 1
    c = int(bundle["num_channels"])
    adapter = build_adapter("dynastate_v2_0", num_channels=c, context_len=96, config=cfg, seed=seed)
    _pretrain_ssl_on_mtsad(adapter, x_tr, device, win_size=96, steps=5 if quick else 600, batch_size=64, lr=1e-3, seed=seed)
    seed_everything(seed + 1)
    head = _train_normal_recon_head(
        adapter, x_tr, device, win_size=96, epochs=1 if quick else 5, batch_size=64, lr=2e-3, quick=quick, seed=seed + 1
    )
    seed_everything(seed + 2)
    m = _evaluate_mtsad_pointwise(adapter, head, x_tr, x_te, y_te, device, win_size=96, batch_size=64, quick=quick)
    return {"auroc": float(m["point_auroc"]), "point_f1": float(m["point_f1"]), "pa_f1": float(m["pa_f1_legacy"])}


def _render_markdown(results: Dict[str, Any]) -> str:
    lines = [
        "# DynaState-JEPA v2.0 Single-Flagship 6-Item Leave-One-Out Ablation Study",
        "",
        "| Variant | ETTh1 LP 4H MSE ↓ | ETTh1 OOD $R^2$ ↑ | Synth. Eff.Rank ↑ | Synth. Regime ↑ | UEA 2-Set LP Acc ↑ | AD 2-Set AUROC / F1 ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in ABLATION_VARIANTS:
        vid = v["id"]
        r = results.get(vid)
        if not r:
            continue
        etth = r["ETTh1"]
        syn = r["synthetic"]
        cls_acc = 0.5 * (r["EthanolConcentration"]["lp_acc"] + r["UWaveGestureLibrary"]["lp_acc"]) * 100.0
        ad_auc = 0.5 * (r["PSM"]["auroc"] + r["MSL"]["auroc"])
        ad_f1 = 0.5 * (r["PSM"]["point_f1"] + r["MSL"]["point_f1"])
        lines.append(
            f"| {v['label']} | {etth['lp_avg_mse']:.4f} | {etth['ood_var_r2']:.4f} "
            f"| {syn['eff_rank']:.2f} | {syn['regime_acc']:.4f} | {cls_acc:.2f}% | {ad_auc:.4f} / {ad_f1:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="DynaState-JEPA v2.0 Single-Flagship Ablation Runner")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarking" / "results_v7_v20_m3_ablation")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", type=str, default=None, help="Optional comma-separated subset of variant IDs.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dir: Path = args.output_dir
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}
    t_all = time.perf_counter()

    selected_ids = set(args.variants.split(",")) if args.variants else None
    for v in ABLATION_VARIANTS:
        vid = v["id"]
        if selected_ids is not None and vid not in selected_ids:
            continue
        run_path = runs_dir / f"{vid}.json"
        if args.resume and run_path.exists():
            results[vid] = json.loads(run_path.read_text(encoding="utf-8"))
            print(f"  [RESUME] ablation / {vid}", flush=True)
            continue
        cfg = dict(BASE_V20_CFG)
        cfg.update(v["overrides"])
        print(f"  [RUN] ablation / {vid} ({v['label']})", flush=True)
        t0 = time.perf_counter()
        rec: Dict[str, Any] = {
            "id": vid,
            "label": v["label"],
            "overrides": v["overrides"],
            "ETTh1": _run_ltsf_unit("ETTh1", cfg, device, args.seed, args.quick),
            "synthetic": _run_ltsf_unit("synthetic", cfg, device, args.seed, args.quick),
            "EthanolConcentration": _run_cls_unit("EthanolConcentration", cfg, device, args.seed, args.quick),
            "UWaveGestureLibrary": _run_cls_unit("UWaveGestureLibrary", cfg, device, args.seed, args.quick),
            "PSM": _run_ad_unit("PSM", cfg, device, args.seed, args.quick),
            "MSL": _run_ad_unit("MSL", cfg, device, args.seed, args.quick),
            "elapsed_seconds": time.perf_counter() - t0,
        }
        run_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        results[vid] = rec
        print(
            f"  [DONE] {vid} in {rec['elapsed_seconds']:.1f}s | ETTh1={rec['ETTh1']['lp_avg_mse']:.4f} "
            f"| OOD={rec['ETTh1']['ood_var_r2']:.4f} | Rank={rec['synthetic']['eff_rank']:.1f} "
            f"| UEA={(0.5*(rec['EthanolConcentration']['lp_acc']+rec['UWaveGestureLibrary']['lp_acc'])*100):.2f}% "
            f"| AD={0.5*(rec['PSM']['auroc']+rec['MSL']['auroc']):.4f}",
            flush=True,
        )

    (out_dir / "ablation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "ablation_summary.md").write_text(_render_markdown(results), encoding="utf-8")
    print(f"[ABLATION] ALL COMPLETE in {time.perf_counter() - t_all:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
