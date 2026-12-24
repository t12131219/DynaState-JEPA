"""B1: Protocol v8 6-Item Leave-One-Out Ablation Suite for DynaState-JEPA v2.1.

Evaluates the exact DynaState-JEPA v2.1 flagship under Protocol v8 hyperparameters
(lr=3e-4, wd=0.05, warmup+cosine, chronological val early stopping, converged 4+15 FT,
Equal-Readout Pure Neural UEA, and 100% Native Zero-Head SSL AD + VUS-PR) with one
architectural component removed at a time across:
  1. LTSF + World-Model Moat: weather, ETTh1, synthetic (4H LP & FT MSE, OOD_var, s_slow, Eff.Rank)
  2. UEA Classification: SpokenArabicDigits, UWaveGestureLibrary (LP & Pure Neural Acc)
  3. MTSAD Anomaly Detection: MSL, SMAP (100% Native Zero-Head AUROC / VUS-PR & Combined VUS-PR)

Outputs:
  - benchmarking/results_v8_ablation/ablation_results.json
  - benchmarking/results_v8_ablation/ablation_summary.md
  - paper_assets/tables/table6_v21_ablation.tex
"""

from __future__ import annotations

import argparse
import gc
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

BASE_V21_CFG: Dict[str, Any] = {
    "n_slots": 4,
    "patch_len": "auto",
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
    {"id": "full", "label": "DynaState-JEPA v2.1 (Full)", "overrides": {}},
    {"id": "wo_sigreg", "label": "w/o SIGReg (Anti-Collapse)", "overrides": {"sig_weight": 0.0}},
    {"id": "wo_lag_graph", "label": "w/o Causal Lag Graph", "overrides": {"use_lag_graph": False}},
    {"id": "wo_state_gate", "label": "w/o Decoupled State Gate", "overrides": {"use_state_gate": False}},
    {"id": "wo_koopman_disp", "label": "w/o Koopman & Disp. Prior", "overrides": {"use_koopman_disp": False}},
    {"id": "wo_spectral", "label": "w/o Spectral Periodic Res.", "overrides": {"use_spectral_residual": False}},
    {"id": "single_slot", "label": "Single-Slot PMA ($M_s=1$)", "overrides": {"n_slots": 1}},
]


def _run_ltsf_unit(ds: str, cfg: Dict[str, Any], device: torch.device, seed: int, quick: bool) -> Dict[str, Any]:
    seed_everything(seed)
    train_loader, val_loader, spec = make_pretrain_loaders(
        ds, context_len=336, batch_size=64, seed=seed, quick=quick
    )
    adapter = build_adapter("dynastate_v2_1", num_channels=spec.num_channels, context_len=336, config=cfg, seed=seed)
    steps = 3 if quick else (1000 if ds in ("ETTh1", "synthetic") else 2000)
    adapter.pretrain(train_loader, val_loader, steps=steps, device=device, lr=3e-4, weight_decay=5e-2)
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
        freeze_epochs=1 if quick else 4,
        finetune_epochs=2 if quick else 15,
        run_finetune=True,
        batch_size=64,
        max_steps_per_epoch=4 if quick else 200,
        backbone_lr=2e-4,
        head_lr=1e-3,
        patience=4,
        seed=seed,
        quick=quick,
    )
    lp = track_b["linear_probe"]
    ft = track_b["finetune"]
    out: Dict[str, Any] = {
        "lp_avg_mse": float(np.mean([lp[str(h)]["mse"] for h in (96, 192, 336, 720)])),
        "ft_avg_mse": float(np.mean([ft[str(h)]["mse"] for h in (96, 192, 336, 720)])),
        "ood_var_r2": float(track_a["ood_var_r2"]),
        "eff_rank": float(track_a["global_effective_rank"]),
    }
    if "synthetic_state_r2" in track_a:
        out["s_slow"] = float(track_a["synthetic_state_r2"]["s_slow"])
        out["s_osc"] = float(track_a["synthetic_state_r2"]["s_osc"])
        out["regime_acc"] = float(track_a["synthetic_regime_acc"])
    del adapter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def _run_cls_unit(ds: str, cfg: Dict[str, Any], device: torch.device, seed: int, quick: bool) -> Dict[str, Any]:
    seed_everything(seed)
    bundle = load_uea_dataset(ds, root=CLS_DATA_ROOT)
    x_tr, y_tr, x_te, y_te = bundle["x_train"], bundle["y_train"], bundle["x_test"], bundle["y_test"]
    if quick:
        rng = np.random.default_rng(seed)
        idx_tr = rng.permutation(len(x_tr))[:64]
        idx_te = rng.permutation(len(x_te))[:32]
        x_tr, y_tr = x_tr[idx_tr], y_tr[idx_tr]
        x_te, y_te = x_te[idx_te], y_te[idx_te]
    adapter = build_adapter(
        "dynastate_v2_1",
        num_channels=int(bundle["num_channels"]),
        context_len=int(bundle["seq_len"]),
        config=cfg,
        seed=seed,
    )
    _pretrain_ssl_on_uea(adapter, x_tr, device, steps=5 if quick else 800, batch_size=32, lr=1e-3, seed=seed)
    tr_f = _extract_global_features(adapter, x_tr, device, batch_size=32)
    te_f = _extract_global_features(adapter, x_te, device, batch_size=32)
    seed_everything(seed + 1)
    lp = _eval_linear_probe(tr_f, y_tr, te_f, y_te, seed=seed)

    # Pure Neural control (strip scale_summary)
    adapter.config["include_scale_summary"] = False
    tr_pn = _extract_global_features(adapter, x_tr, device, batch_size=32)
    te_pn = _extract_global_features(adapter, x_te, device, batch_size=32)
    seed_everything(seed + 2)
    lp_pn = _eval_linear_probe(tr_pn, y_tr, te_pn, y_te, seed=seed)
    del adapter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "lp_acc": float(lp["accuracy"]),
        "lp_f1": float(lp["macro_f1"]),
        "pure_neural_acc": float(lp_pn["accuracy"]),
    }


def _run_ad_unit(ds: str, cfg: Dict[str, Any], device: torch.device, seed: int, quick: bool) -> Dict[str, Any]:
    seed_everything(seed)
    bundle = load_mtsad_dataset(ds, root=AD_DATA_ROOT)
    x_tr, x_te, y_te = bundle["x_train"], bundle["x_test"], bundle["y_test"]
    if quick:
        x_tr, x_te, y_te = x_tr[:4000], x_te[:4000], y_te[:4000]
        if y_te.sum() == 0:
            y_te[1000:1100] = 1
    c = int(bundle["num_channels"])
    adapter = build_adapter("dynastate_v2_1", num_channels=c, context_len=96, config=cfg, seed=seed)
    _pretrain_ssl_on_mtsad(adapter, x_tr, device, win_size=96, steps=5 if quick else 1000, batch_size=64, lr=1e-3, seed=seed)
    seed_everything(seed + 1)
    head = _train_normal_recon_head(
        adapter, x_tr, device, win_size=96, epochs=1 if quick else 5, batch_size=64, lr=2e-3, quick=quick, seed=seed + 1
    )
    seed_everything(seed + 2)
    m = _evaluate_mtsad_pointwise(adapter, head, x_tr, x_te, y_te, device, win_size=96, batch_size=64, quick=quick)
    del adapter
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "native_auroc": float(m["native_auroc"]),
        "native_vus_pr": float(m["native_vus_pr"]),
        "combined_auroc": float(m["point_auroc"]),
        "combined_vus_pr": float(m["vus_pr"]),
    }


def _render_markdown(results: Dict[str, Any]) -> str:
    lines = [
        "# DynaState-JEPA v2.1 — Protocol v8 Leave-One-Out 6-Item Ablation Study",
        "",
        "| Variant | Weather FT MSE ↓ | ETTh1 FT MSE ↓ | Synth. $s_{\\text{slow}}$ $R^2$ ↑ | Synth. Eff.Rank ↑ | UEA 2-Set LP (Pure Neural) ↑ | AD 2-Set Native AUROC / VUS-PR ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for v in ABLATION_VARIANTS:
        vid = v["id"]
        r = results.get(vid)
        if not r:
            continue
        wea = r["weather"]
        etth = r["ETTh1"]
        syn = r["synthetic"]
        uea_lp = 50.0 * (r["SpokenArabicDigits"]["lp_acc"] + r["UWaveGestureLibrary"]["lp_acc"])
        uea_pn = 50.0 * (r["SpokenArabicDigits"]["pure_neural_acc"] + r["UWaveGestureLibrary"]["pure_neural_acc"])
        ad_auc = 0.5 * (r["MSL"]["native_auroc"] + r["SMAP"]["native_auroc"])
        ad_vus = 0.5 * (r["MSL"]["native_vus_pr"] + r["SMAP"]["native_vus_pr"])
        lines.append(
            f"| {v['label']} | {wea['ft_avg_mse']:.4f} | {etth['ft_avg_mse']:.4f} "
            f"| {syn['s_slow']:+.4f} | {syn['eff_rank']:.2f} "
            f"| {uea_lp:.2f}% ({uea_pn:.2f}%) | {ad_auc:.4f} / {ad_vus:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_latex(results: Dict[str, Any]) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Leave-one-out 6-item architectural ablation of \textbf{DynaState-JEPA v2.1} under Protocol v8 across forecasting (Weather, ETTh1 4H E2E FT MSE $\downarrow$), white-box representation geometry (Synthetic $s_{\text{slow}}$ $R^2$ $\uparrow$ \& Effective Rank $\uparrow$), UEA classification (SpokenArabicDigits + UWaveGestureLibrary Avg LP / Pure Neural Acc $\uparrow$), and 100\% Native Zero-Head AD (MSL + SMAP Avg AUROC / VUS-PR $\uparrow$).}",
        r"\label{tab:v21_ablation}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Variant & Weather FT $\downarrow$ & ETTh1 FT $\downarrow$ & Synth. $s_{\text{slow}}$ $R^2$ $\uparrow$ & Synth. Eff. Rank $\uparrow$ & UEA LP (Pure Neural) $\uparrow$ & Native AD AUROC / VUS-PR $\uparrow$ \\",
        r"\midrule",
    ]
    rows_data = []
    for v in ABLATION_VARIANTS:
        vid = v["id"]
        if vid not in results:
            continue
        r = results[vid]
        lbl_tex = v["label"].replace("&", r"\&")
        rows_data.append({
            "id": vid,
            "label": r"\textbf{" + lbl_tex + "}" if vid == "full" else lbl_tex,
            "wea": r["weather"]["ft_avg_mse"],
            "etth": r["ETTh1"]["ft_avg_mse"],
            "sslow": r["synthetic"]["s_slow"],
            "rank": r["synthetic"]["eff_rank"],
            "uea": 50.0 * (r["SpokenArabicDigits"]["lp_acc"] + r["UWaveGestureLibrary"]["lp_acc"]),
            "uea_pn": 50.0 * (r["SpokenArabicDigits"]["pure_neural_acc"] + r["UWaveGestureLibrary"]["pure_neural_acc"]),
            "ad_auc": 0.5 * (r["MSL"]["native_auroc"] + r["SMAP"]["native_auroc"]),
            "ad_vus": 0.5 * (r["MSL"]["native_vus_pr"] + r["SMAP"]["native_vus_pr"]),
        })
    if rows_data:
        b_wea = min(d["wea"] for d in rows_data)
        b_etth = min(d["etth"] for d in rows_data)
        b_sslow = max(d["sslow"] for d in rows_data)
        b_rank = max(d["rank"] for d in rows_data)
        b_uea = max(d["uea"] for d in rows_data)
        b_ad = max(d["ad_auc"] for d in rows_data)
        for idx, d in enumerate(rows_data):
            f_wea = rf"\textbf{{{d['wea']:.4f}}}" if abs(d["wea"] - b_wea) < 1e-12 else f"{d['wea']:.4f}"
            f_etth = rf"\textbf{{{d['etth']:.4f}}}" if abs(d["etth"] - b_etth) < 1e-12 else f"{d['etth']:.4f}"
            f_ss = rf"\textbf{{{d['sslow']:+.4f}}}" if abs(d["sslow"] - b_sslow) < 1e-12 else f"{d['sslow']:+.4f}"
            f_rk = rf"\textbf{{{d['rank']:.2f}}}" if abs(d["rank"] - b_rank) < 1e-12 else f"{d['rank']:.2f}"
            f_uea = rf"\textbf{{{d['uea']:.2f}\%}} ({d['uea_pn']:.2f}\%)" if abs(d["uea"] - b_uea) < 1e-12 else f"{d['uea']:.2f}\\% ({d['uea_pn']:.2f}\\%)"
            f_ad = rf"\textbf{{{d['ad_auc']:.4f}}} / {d['ad_vus']:.4f}" if abs(d["ad_auc"] - b_ad) < 1e-12 else f"{d['ad_auc']:.4f} / {d['ad_vus']:.4f}"
            lines.append(f"{d['label']} & {f_wea} & {f_etth} & {f_ss} & {f_rk} & {f_uea} & {f_ad} \\\\")
            if idx == 0:
                lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}", ""]
    return "\n".join(lines)


def _try_load_full_v21(seed: int) -> Dict[str, Any] | None:
    """Reuse exact Protocol v8 Full v2.1 results when seed=42 so zero GPU is wasted."""
    if seed != 42:
        return None
    ltsf_p = ROOT / "benchmarking" / "results_v8_ltsf" / "sota_results.json"
    cls_p = ROOT / "benchmarking" / "results_v8_cls" / "cls_results.json"
    ad_p = ROOT / "benchmarking" / "results_v8_ad" / "ad_results.json"
    if not (ltsf_p.exists() and cls_p.exists() and ad_p.exists()):
        return None
    ltsf = json.loads(ltsf_p.read_text(encoding="utf-8"))
    cls_runs = json.loads(cls_p.read_text(encoding="utf-8"))["runs"]
    ad_runs = json.loads(ad_p.read_text(encoding="utf-8"))["runs"]
    rec: Dict[str, Any] = {"id": "full", "label": "DynaState-JEPA v2.1 (Full)", "overrides": {}}
    for ds in ("weather", "ETTh1", "synthetic"):
        e = ltsf[ds]["dynastate_v2_1"]
        tb = e["track_b"]
        ta = e["track_a"]
        entry = {
            "lp_avg_mse": float(np.mean([tb["linear_probe"][str(h)]["mse"] for h in (96, 192, 336, 720)])),
            "ft_avg_mse": float(np.mean([tb["finetune"][str(h)]["mse"] for h in (96, 192, 336, 720)])),
            "ood_var_r2": float(ta["ood_var_r2"]),
            "eff_rank": float(ta["global_effective_rank"]),
        }
        if "synthetic_state_r2" in ta:
            entry["s_slow"] = float(ta["synthetic_state_r2"]["s_slow"])
            entry["s_osc"] = float(ta["synthetic_state_r2"]["s_osc"])
            entry["regime_acc"] = float(ta["synthetic_regime_acc"])
        rec[ds] = entry
    for ds in ("SpokenArabicDigits", "UWaveGestureLibrary"):
        e = cls_runs[f"{ds}__dynastate_v2_1"]
        rec[ds] = {
            "lp_acc": float(e["linear_probe"]["accuracy"]),
            "lp_f1": float(e["linear_probe"]["macro_f1"]),
            "pure_neural_acc": float(e["linear_probe_pure_neural"]["accuracy"]),
        }
    for ds in ("MSL", "SMAP"):
        m = ad_runs[f"{ds}__dynastate_v2_1"]["metrics"]
        rec[ds] = {
            "native_auroc": float(m["native_auroc"]),
            "native_vus_pr": float(m["native_vus_pr"]),
            "combined_auroc": float(m["point_auroc"]),
            "combined_vus_pr": float(m["vus_pr"]),
        }
    rec["elapsed_seconds"] = 0.0
    rec["reused_from_v8"] = True
    return rec


def main() -> None:
    parser = argparse.ArgumentParser(description="B1: DynaState-JEPA v2.1 Protocol v8 Ablation Runner")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarking" / "results_v8_ablation")
    parser.add_argument("--tex-out", type=Path, default=ROOT / "paper_assets" / "tables" / "table6_v21_ablation.tex")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variants", type=str, default=None)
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
            print(f"  [RESUME] v2.1 ablation / {vid}", flush=True)
            continue
        if vid == "full" and not args.quick:
            reused = _try_load_full_v21(args.seed)
            if reused is not None:
                run_path.write_text(json.dumps(reused, indent=2), encoding="utf-8")
                results[vid] = reused
                print(f"  [REUSE-V8] v2.1 ablation / full (exact Protocol v8 numbers)", flush=True)
                continue
        cfg = dict(BASE_V21_CFG)
        cfg.update(v["overrides"])
        print(f"  [RUN] v2.1 ablation / {vid} ({v['label']})", flush=True)
        t0 = time.perf_counter()
        rec: Dict[str, Any] = {
            "id": vid,
            "label": v["label"],
            "overrides": v["overrides"],
            "weather": _run_ltsf_unit("weather", cfg, device, args.seed, args.quick),
            "ETTh1": _run_ltsf_unit("ETTh1", cfg, device, args.seed, args.quick),
            "synthetic": _run_ltsf_unit("synthetic", cfg, device, args.seed, args.quick),
            "SpokenArabicDigits": _run_cls_unit("SpokenArabicDigits", cfg, device, args.seed, args.quick),
            "UWaveGestureLibrary": _run_cls_unit("UWaveGestureLibrary", cfg, device, args.seed, args.quick),
            "MSL": _run_ad_unit("MSL", cfg, device, args.seed, args.quick),
            "SMAP": _run_ad_unit("SMAP", cfg, device, args.seed, args.quick),
            "elapsed_seconds": time.perf_counter() - t0,
        }
        run_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        results[vid] = rec
        uea_lp = 50.0 * (rec["SpokenArabicDigits"]["lp_acc"] + rec["UWaveGestureLibrary"]["lp_acc"])
        ad_auc = 0.5 * (rec["MSL"]["native_auroc"] + rec["SMAP"]["native_auroc"])
        print(
            f"  [DONE] {vid} in {rec['elapsed_seconds']:.1f}s | Weather FT={rec['weather']['ft_avg_mse']:.4f} "
            f"| ETTh1 FT={rec['ETTh1']['ft_avg_mse']:.4f} | Rank={rec['synthetic']['eff_rank']:.1f} "
            f"| UEA={uea_lp:.2f}% | NativeAD={ad_auc:.4f}",
            flush=True,
        )

    (out_dir / "ablation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "ablation_summary.md").write_text(_render_markdown(results), encoding="utf-8")
    if args.tex_out:
        args.tex_out.parent.mkdir(parents=True, exist_ok=True)
        args.tex_out.write_text(_render_latex(results), encoding="utf-8")
    print(f"[B1 ABLATION v2.1] ALL COMPLETE in {time.perf_counter() - t_all:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
