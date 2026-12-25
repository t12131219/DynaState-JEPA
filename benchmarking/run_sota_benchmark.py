#!/usr/bin/env python3
"""Top-venue LTSF-aligned SOTA benchmarking runner (Dual-Protocol: Linear Probe + Fine-Tune).

Features:
  - Standard LTSF protocol: L=336, H in {96, 192, 336, 720}, ETTh 12/4/4 split, stride=1 full test
  - Track A: OOD_var unseen-channel decoding + synthetic state/regime probes + effective rank
  - Track B (Protocol 1): Frozen Linear Probing (Flatten-Patch Head / official TS2Vec Ridge)
  - Track B (Protocol 2): End-to-End Fine-Tuning (ShuffleMTM-aligned freeze + unfreeze schedule)
  - Atomic per-(dataset, model) JSON checkpointing with ``--resume`` safety
  - Renders ``sota_summary.md`` and paper-ready ``sota_table.tex`` (both Linear Probe & Fine-Tune tables)
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (_PROJECT_ROOT / "src", _PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarking.adapters import ADAPTER_REGISTRY, build_adapter
from benchmarking.data import DATASET_REGISTRY, make_pretrain_loaders
from benchmarking.evaluators import evaluate_track_a, evaluate_track_b_dlinear, evaluate_track_b_ssl
from benchmarking.seeding import seed_everything
from benchmarking.world_model_moat import (
    evaluate_track_c_blackout,
    evaluate_track_d_graph_recovery,
    evaluate_track_d_relational_anomaly,
)


MODEL_DISPLAY_NAMES = {
    "dynastate_v1_3": "DynaState-JEPA v1.3",
    "dynastate_v1_4": "DynaState-JEPA v1.4",
    "dynastate_v1_5": "DynaState-JEPA v1.5 (Ours)",
    "dynastate_v1_6": "DynaState-JEPA v1.6 (Ours)",
    "dynastate_v1_7": "DynaState-JEPA v1.7 (Ours)",
    "dynastate_v1_8": "DynaState-JEPA v1.8 (Ours)",
    "dynastate_v1_9": "DynaState-JEPA v1.9 (Ours)",
    "dynastate_v2_0": "DynaState-JEPA v2.0",
    "dynastate_v2_1": "DynaState-JEPA v2.1 (Ours)",
    "dynastate_v2_1_random": "DynaState v2.1 (Random Init)",
    "dynastate_v2_2": "DynaState-JEPA v2.2 (Ours)",
    "dynastate_v2_2_random": "DynaState v2.2 (Random Init)",
    "ts2vec": "TS2Vec",
    "tfc": "TF-C",
    "shufflemtm": "ShuffleMTM",
    "timesiam": "TimeSiam",
    "tsjepa": "TS-JEPA",
    "tsjepa_random": "TS-JEPA (Random Init)",
    "dlinear": "DLinear (AAAI'23, Sup.)",
    "revin_dlinear": "RevIN-DLinear (Sup. Ref.)",
}


def save_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _fmt(val: Optional[float], digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and (val != val)):
        return "—"
    return f"{val:.{digits}f}"


def _render_track_b_md(
    title: str,
    protocol_key: str,
    all_results: Dict[str, Dict[str, Any]],
    datasets: List[str],
    models: List[str],
    horizons: List[int],
) -> List[str]:
    lines = [
        f"## {title}",
        "",
        "| Dataset | H | " + " | ".join(MODEL_DISPLAY_NAMES.get(m, m) for m in models) + " |",
        "|---|---:|" + "|".join(["---:" for _ in models]) + "|",
    ]
    for ds in datasets:
        for h in horizons:
            row = [ds, str(h)]
            for m in models:
                tb = all_results.get(ds, {}).get(m, {}).get("track_b", {}).get(protocol_key, {}).get(str(h), {})
                if "mse" in tb and "mae" in tb:
                    row.append(f"{tb['mse']:.4f} / {tb['mae']:.4f}")
                else:
                    row.append("—")
            lines.append("| " + " | ".join(row) + " |")
    return lines


def _render_track_b_tex(
    caption: str,
    label: str,
    protocol_key: str,
    all_results: Dict[str, Dict[str, Any]],
    datasets: List[str],
    models: List[str],
    ssl_models: List[str],
    horizons: List[int],
) -> List[str]:
    col_spec = "ll" + "c" * len(models)
    tex = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Dataset & Horizon & " + " & ".join(MODEL_DISPLAY_NAMES.get(m, m).replace("_", "\\_") for m in models) + " \\\\",
        "\\midrule",
    ]
    for idx_ds, ds in enumerate(datasets):
        for idx_h, h in enumerate(horizons):
            ssl_mses = {
                m: all_results.get(ds, {}).get(m, {}).get("track_b", {}).get(protocol_key, {}).get(str(h), {}).get("mse")
                for m in ssl_models
            }
            valid_mses = [v for v in ssl_mses.values() if v is not None]
            best_mse = min(valid_mses) if valid_mses else None

            cells = [ds.replace("_", "\\_") if idx_h == 0 else "", str(h)]
            for m in models:
                tb = all_results.get(ds, {}).get(m, {}).get("track_b", {}).get(protocol_key, {}).get(str(h), {})
                if "mse" in tb and "mae" in tb:
                    s = f"{tb['mse']:.4f} / {tb['mae']:.4f}"
                    if m in ssl_models and best_mse is not None and abs(tb["mse"] - best_mse) < 1e-12:
                        s = f"\\textbf{{{s}}}"
                    cells.append(s)
                else:
                    cells.append("--")
            tex.append(" & ".join(cells) + " \\\\")
        if idx_ds < len(datasets) - 1:
            tex.append("\\midrule")
    tex += [
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table*}",
    ]
    return tex


def generate_reports(
    all_results: Dict[str, Dict[str, Any]],
    datasets: List[str],
    models: List[str],
    horizons: List[int],
    output_dir: Path,
    run_finetune: bool,
) -> None:
    """Render sota_summary.md and publication-ready sota_table.tex."""
    ssl_models = [m for m in models if m not in ("dlinear", "revin_dlinear")]
    md_lines: List[str] = [
        "# DynaState-JEPA v2.1 vs. SOTA Time-Series SSL Benchmark (Protocol v8, Top-Venue LTSF Aligned, $L=336$)",
        "",
        "## Track A: Unseen-Channel State Decoding (`OOD_var` $R^2$ ↑)",
        "",
        "| Dataset | " + " | ".join(MODEL_DISPLAY_NAMES.get(m, m) for m in ssl_models) + " |",
        "|---|" + "|".join(["---:" for _ in ssl_models]) + "|",
    ]
    for ds in datasets:
        row = [ds]
        for m in ssl_models:
            r2 = all_results.get(ds, {}).get(m, {}).get("track_a", {}).get("ood_var_r2")
            row.append(_fmt(r2, 4))
        md_lines.append("| " + " | ".join(row) + " |")

    if "synthetic" in all_results and all_results["synthetic"]:
        md_lines += [
            "",
            "### Synthetic White-Box State Recovery ($R^2$ ↑) & Regime Accuracy (↑)",
            "",
            "| Model | `s_slow` $R^2$ | `s_osc` $R^2$ | `s_fast` $R^2$ | Regime Acc | `OOD_var` $R^2$ | Eff. Rank |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m in ssl_models:
            ta = all_results.get("synthetic", {}).get(m, {}).get("track_a", {})
            sr = ta.get("synthetic_state_r2", {})
            md_lines.append(
                f"| {MODEL_DISPLAY_NAMES.get(m, m)} | {_fmt(sr.get('s_slow'))} | {_fmt(sr.get('s_osc'))} | "
                f"{_fmt(sr.get('s_fast'))} | {_fmt(ta.get('synthetic_regime_acc'))} | "
                f"{_fmt(ta.get('ood_var_r2'))} | {_fmt(ta.get('global_effective_rank'), 2)} |"
            )

    md_lines.append("")
    md_lines += _render_track_b_md(
        "Track B-1: Frozen Linear Probing (Flatten-Patch Head / TS2Vec Ridge, stride=1 Full Test, MSE ↓ / MAE ↓)",
        "linear_probe",
        all_results,
        datasets,
        models,
        horizons,
    )

    if run_finetune:
        md_lines.append("")
        md_lines += _render_track_b_md(
            "Track B-2: End-to-End Fine-Tuning (ShuffleMTM Protocol, stride=1 Full Test, MSE ↓ / MAE ↓)",
            "finetune",
            all_results,
            datasets,
            models,
            horizons,
        )

    # Track C: Catastrophic Sensor Blackout (30% / 50% Virtual Sensing)
    has_track_c = any(
        "track_c" in all_results.get(ds, {}).get(m, {})
        for ds in datasets for m in ssl_models
    )
    if has_track_c:
        md_lines += [
            "",
            "## Track C: Catastrophic Sensor Blackout — Virtual Sensing (30% & 50% Permanent Drop, MSE ↓ / $R^2$ ↑)",
            "",
            "| Dataset | Blackout | " + " | ".join(MODEL_DISPLAY_NAMES.get(m, m) for m in ssl_models) + " |",
            "|---|---|" + "|".join(["---:" for _ in ssl_models]) + "|",
        ]
        for ds in datasets:
            for bkey in ("blackout_30pct", "blackout_50pct"):
                row = [ds, bkey.replace("blackout_", "")]
                for m in ssl_models:
                    tc = all_results.get(ds, {}).get(m, {}).get("track_c", {}).get(bkey, {})
                    if tc.get("mse") is not None and tc.get("r2") is not None:
                        row.append(f"{tc['mse']:.4f} / {tc['r2']:.4f}")
                    else:
                        row.append("—")
                md_lines.append("| " + " | ".join(row) + " |")

    # Track D: Silent Relational Anomaly Detection & Counterfactual do()
    has_track_d = any(
        "track_d" in all_results.get(ds, {}).get(m, {})
        for ds in datasets for m in ssl_models
    )
    if has_track_d:
        md_lines += [
            "",
            "## Track D-1: Silent Relational / Coupling Anomaly Detection (Unified Fair Score AUROC / PR-AUC ↑, + Graph-Break & Raw-Corr Diagnostics)",
            "",
            "| Dataset | Raw-Corr Ref. | " + " | ".join(MODEL_DISPLAY_NAMES.get(m, m) for m in ssl_models) + " |",
            "|---|---:|" + "|".join(["---:" for _ in ssl_models]) + "|",
        ]
        for ds in datasets:
            if not any("anomaly" in all_results.get(ds, {}).get(m, {}).get("track_d", {}) for m in ssl_models):
                continue
            raw_ref = None
            for m in ssl_models:
                an = all_results.get(ds, {}).get(m, {}).get("track_d", {}).get("anomaly", {})
                if "raw_corr_baseline_auroc" in an:
                    raw_ref = an["raw_corr_baseline_auroc"]
                    break
            row = [ds, _fmt(raw_ref, 4)]
            for m in ssl_models:
                an = all_results.get(ds, {}).get(m, {}).get("track_d", {}).get("anomaly", {})
                if "total_auroc" in an and "total_ap" in an:
                    cell = f"{an['total_auroc']:.4f} / {an['total_ap']:.4f}"
                    if "graph_break_auroc" in an:
                        cell += f" (G:{an['graph_break_auroc']:.4f})"
                    row.append(cell)
                else:
                    row.append("—")
            md_lines.append("| " + " | ".join(row) + " |")

        if "synthetic" in all_results and any(
            "graph_recovery" in all_results["synthetic"].get(m, {}).get("track_d", {}) for m in ssl_models
        ):
            md_lines += [
                "",
                "### Track D-2: White-Box Causal Lag-Graph Edge Recovery (Edge AUROC ↑ / Edge AP ↑ / Top-K Prec. ↑)",
                "",
                "| Model | Edge AUROC ↑ | Edge AP ↑ | Top-K Precision ↑ |",
                "|---|---:|---:|---:|",
            ]
            for m in ssl_models:
                gr = all_results["synthetic"].get(m, {}).get("track_d", {}).get("graph_recovery", {})
                if gr:
                    md_lines.append(
                        f"| {MODEL_DISPLAY_NAMES.get(m, m)} | {_fmt(gr.get('edge_auroc'))} | "
                        f"{_fmt(gr.get('edge_ap'))} | {_fmt(gr.get('topk_precision'))} |"
                    )

    # 2x2 JEPA Backbone Diagnostic Matrix (Dense Attention vs. Structured Spine x w/o vs. w/ JEPA)
    diag_models = ("dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "tsjepa_random")
    if all(m in ssl_models for m in diag_models):
        md_lines += [
            "",
            "## 2x2 Temporal JEPA Backbone Diagnostic (Avg 4H MSE ↓ & Pretraining Gain $\\Delta_{\\text{JEPA}}$)",
            "",
            "| Dataset | Protocol | TS-JEPA (Rand) | TS-JEPA (JEPA) | $\\Delta$ TS-JEPA | DynaState v2.1 (Rand) | DynaState v2.1 (JEPA) | $\\Delta$ DynaState |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for ds in datasets:
            for proto in ("linear_probe", "finetune") if run_finetune else ("linear_probe",):
                vals = {}
                for m in diag_models:
                    tb = all_results.get(ds, {}).get(m, {}).get("track_b", {}).get(proto, {})
                    ms = [tb[str(h)]["mse"] for h in horizons if str(h) in tb and "mse" in tb[str(h)]]
                    vals[m] = sum(ms) / len(ms) if ms else None
                if all(v is not None for v in vals.values()):
                    dt = 100.0 * (vals["tsjepa_random"] - vals["tsjepa"]) / max(vals["tsjepa_random"], 1e-9)
                    dd = 100.0 * (vals["dynastate_v2_1_random"] - vals["dynastate_v2_1"]) / max(vals["dynastate_v2_1_random"], 1e-9)
                    md_lines.append(
                        f"| {ds} | {proto} | {vals['tsjepa_random']:.4f} | {vals['tsjepa']:.4f} | {dt:+.2f}% | "
                        f"{vals['dynastate_v2_1_random']:.4f} | {vals['dynastate_v2_1']:.4f} | {dd:+.2f}% |"
                    )

    md_lines += [
        "",
        "## Efficiency Profile (Params, Peak VRAM MB, ms/step)",
        "",
        "| Dataset | Model | Params | Peak VRAM (MB) | ms/step | Final Loss |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for ds in datasets:
        for m in ssl_models:
            pre = all_results.get(ds, {}).get(m, {}).get("pretrain", {})
            if pre:
                md_lines.append(
                    f"| {ds} | {MODEL_DISPLAY_NAMES.get(m, m)} | {pre.get('num_params', 0):,} | "
                    f"{_fmt(pre.get('peak_vram_mb'), 1)} | {_fmt(pre.get('step_ms'), 2)} | {_fmt(pre.get('final_loss'), 4)} |"
                )

    (output_dir / "sota_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    tex_lines = ["% Auto-generated by benchmarking/run_sota_benchmark.py (Top-Venue LTSF Aligned, L=336)"]
    tex_lines += _render_track_b_tex(
        "Frozen Linear Probing on standard LTSF ($L=336$, stride=1 full test, MSE / MAE $\\downarrow$). Best SSL in \\textbf{bold}.",
        "tab:sota_linear_probe",
        "linear_probe",
        all_results,
        datasets,
        models,
        ssl_models,
        horizons,
    )
    if run_finetune:
        tex_lines.append("")
        tex_lines += _render_track_b_tex(
            "End-to-End Fine-Tuning on standard LTSF ($L=336$, stride=1 full test, MSE / MAE $\\downarrow$). Best SSL in \\textbf{bold}.",
            "tab:sota_finetune",
            "finetune",
            all_results,
            datasets,
            models,
            ssl_models,
            horizons,
        )
    (output_dir / "sota_table.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Top-Venue LTSF-Aligned SOTA SSL benchmark.")
    parser.add_argument(
        "--config",
        type=Path,
        default=_PROJECT_ROOT / "benchmarking" / "configs" / "sota_benchmark.yaml",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--datasets", type=str, default=None, help="Comma-separated subset of datasets.")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated subset of SSL models.")
    parser.add_argument("--horizons", type=str, default=None, help="Comma-separated forecast horizons.")
    parser.add_argument("--output-dir", type=Path, default=_PROJECT_ROOT / "benchmarking" / "results_v2_ltsf")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test mode.")
    parser.add_argument("--resume", action="store_true", help="Skip completed (dataset, model) JSON runs.")
    parser.add_argument("--no-dlinear", action="store_true", help="Skip supervised DLinear anchor.")
    parser.add_argument("--no-finetune", action="store_true", help="Skip end-to-end fine-tuning protocol.")
    parser.add_argument("--no-moat", action="store_true", help="Skip Stage 2 Track C/D world-model moat suites.")
    parser.add_argument("--save-checkpoints", action="store_true", help="Save pretrained model weights for downstream reuse.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed from config.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))

    datasets = args.datasets.split(",") if args.datasets else list(cfg["datasets"])
    ssl_models = args.models.split(",") if args.models else list(cfg["ssl_models"])
    horizons = [int(h) for h in args.horizons.split(",")] if args.horizons else [int(h) for h in cfg["horizons"]]
    include_dlinear = bool(cfg.get("include_dlinear", True)) and not args.no_dlinear
    include_revin_dlinear = bool(cfg.get("include_revin_dlinear", include_dlinear)) and not args.no_dlinear
    run_finetune = bool(cfg.get("run_finetune", True)) and not args.no_finetune
    run_moat = bool(cfg.get("run_moat", False)) and not args.no_moat

    for ds in datasets:
        if ds not in DATASET_REGISTRY:
            raise ValueError(f"Unknown dataset '{ds}'")
    for m in ssl_models:
        if m not in ADAPTER_REGISTRY:
            raise ValueError(f"Unknown SSL model '{m}'")

    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    context_len = int(cfg.get("context_len", 336))
    train_cfg = cfg.get("training", {})
    batch_size = int(train_cfg.get("batch_size", 64))
    probe_epochs = int(train_cfg.get("probe_epochs", 12))
    freeze_epochs = int(train_cfg.get("freeze_epochs", 4))
    finetune_epochs = int(train_cfg.get("finetune_epochs", 15))
    max_steps_per_epoch = int(train_cfg.get("max_steps_per_epoch", 200))
    backbone_lr = float(train_cfg.get("backbone_lr", 2e-4))
    head_lr = float(train_cfg.get("head_lr", 1e-3))
    patience = int(train_cfg.get("patience", 4))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 5e-2))

    output_dir: Path = args.output_dir
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    if args.save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    sup_models = (["dlinear"] if include_dlinear else []) + (["revin_dlinear"] if include_revin_dlinear else [])
    all_models = list(ssl_models) + sup_models
    all_results: Dict[str, Dict[str, Any]] = {}

    t_global = time.perf_counter()
    print(
        f"[SOTA LTSF v8] device={device} L={context_len} quick={args.quick} resume={args.resume} finetune={run_finetune}",
        flush=True,
    )
    print(f"[SOTA LTSF v8] datasets={datasets} models={all_models} horizons={horizons}", flush=True)

    for ds in datasets:
        all_results[ds] = {}
        high_ch = ds in ("electricity", "traffic")
        small_ds = ds in ("ETTh1", "ETTh2", "synthetic")
        if args.quick:
            pretrain_steps = 3
        elif high_ch:
            pretrain_steps = int(train_cfg.get("high_channel_steps", 1600))
        elif small_ds:
            pretrain_steps = int(train_cfg.get("small_dataset_steps", 1000))
        else:
            pretrain_steps = int(train_cfg.get("pretrain_steps", 2000))

        # Supervised DLinear (Vanilla AAAI'23) & RevIN-DLinear (Reference) anchors
        for sup_name, use_rev in (("dlinear", False), ("revin_dlinear", True)):
            if sup_name not in sup_models:
                continue
            run_file = runs_dir / f"{ds}__{sup_name}.json"
            if args.resume and run_file.exists():
                print(f"  [RESUME] {ds} / {sup_name}", flush=True)
                all_results[ds][sup_name] = json.loads(run_file.read_text(encoding="utf-8"))
            else:
                seed_everything(seed)
                print(f"  [RUN] {ds} / {sup_name} (L={context_len}, use_revin={use_rev}, horizons={horizons})", flush=True)
                t0 = time.perf_counter()
                dlin_res = evaluate_track_b_dlinear(
                    ds,
                    horizons,
                    device,
                    context_len=context_len,
                    probe_epochs=finetune_epochs,
                    batch_size=batch_size,
                    max_steps_per_epoch=max_steps_per_epoch,
                    patience=patience,
                    use_revin=use_rev,
                    seed=seed,
                    quick=args.quick,
                )
                dlin_res["elapsed_seconds"] = time.perf_counter() - t0
                save_json_atomic(run_file, dlin_res)
                all_results[ds][sup_name] = dlin_res
                lp = dlin_res["track_b"]["linear_probe"]
                print(
                    f"  [DONE] {ds} / {sup_name} in {dlin_res['elapsed_seconds']:.1f}s | "
                    + ", ".join(f"H={h}: MSE={lp[str(h)]['mse']:.4f}" for h in horizons),
                    flush=True,
                )

        # Self-supervised models (fresh per-(dataset, model) seed & loader generator)
        for m in ssl_models:
            run_file = runs_dir / f"{ds}__{m}.json"
            if args.resume and run_file.exists():
                print(f"  [RESUME] {ds} / {m}", flush=True)
                all_results[ds][m] = json.loads(run_file.read_text(encoding="utf-8"))
                continue

            seed_everything(seed)
            train_loader, val_loader, spec = make_pretrain_loaders(
                ds, context_len=context_len, batch_size=batch_size, seed=seed, quick=args.quick
            )
            print(f"  [RUN] {ds} (C={spec.num_channels}, L={context_len}) / {m} (steps={pretrain_steps})", flush=True)
            t0 = time.perf_counter()
            model_cfg = dict(cfg.get("model_configs", {}).get(m, {}))
            adapter = build_adapter(m, num_channels=spec.num_channels, context_len=context_len, config=model_cfg, seed=seed)
            pre_metrics = adapter.pretrain(
                train_loader, val_loader, steps=pretrain_steps, device=device, lr=lr, weight_decay=weight_decay
            )
            if args.save_checkpoints:
                torch.save(
                    {
                        "model_name": m,
                        "dataset": ds,
                        "num_channels": spec.num_channels,
                        "context_len": context_len,
                        "model_cfg": model_cfg,
                        "seed": seed,
                        "state_dict": adapter.snapshot_weights(),
                    },
                    ckpt_dir / f"{ds}__{m}.pt",
                )
            seed_everything(seed + 1)
            track_a = evaluate_track_a(
                adapter, ds, device, context_len=context_len, batch_size=batch_size, seed=seed, quick=args.quick
            )
            seed_everything(seed + 2)
            track_b = evaluate_track_b_ssl(
                adapter,
                ds,
                horizons,
                device,
                context_len=context_len,
                probe_epochs=probe_epochs,
                freeze_epochs=freeze_epochs,
                finetune_epochs=finetune_epochs,
                run_finetune=run_finetune,
                batch_size=batch_size,
                max_steps_per_epoch=max_steps_per_epoch,
                backbone_lr=backbone_lr,
                head_lr=head_lr,
                patience=patience,
                seed=seed,
                quick=args.quick,
            )
            track_c = {}
            track_d = {}
            if run_moat:
                seed_everything(seed + 3)
                # Run Track C on ALL 6 datasets (including ETTh1/ETTh2 — zero blanks!)
                track_c = evaluate_track_c_blackout(
                    adapter, ds, device, context_len=context_len, batch_size=batch_size, seed=seed, quick=args.quick
                )
                if ds in ("weather", "synthetic"):
                    track_d["anomaly"] = evaluate_track_d_relational_anomaly(
                        adapter, ds, device, context_len=context_len, batch_size=batch_size, seed=seed, quick=args.quick
                    )
                if ds == "synthetic":
                    track_d["graph_recovery"] = evaluate_track_d_graph_recovery(
                        adapter, device, context_len=context_len, seed=seed, quick=args.quick
                    )
            entry = {
                "dataset": ds,
                "model": m,
                "num_channels": spec.num_channels,
                "context_len": context_len,
                "pretrain": pre_metrics,
                "track_a": track_a,
                "track_b": track_b,
                "track_c": track_c,
                "track_d": track_d,
                "elapsed_seconds": time.perf_counter() - t0,
            }
            save_json_atomic(run_file, entry)
            all_results[ds][m] = entry
            lp = track_b["linear_probe"]
            ft = track_b["finetune"]
            ft_str = (
                " | FT: " + ", ".join(f"H={h}:{ft[str(h)]['mse']:.4f}" for h in horizons)
                if ft
                else ""
            )
            print(
                f"  [DONE] {ds} / {m} in {entry['elapsed_seconds']:.1f}s | OOD={track_a['ood_var_r2']:.4f} | "
                f"LP: " + ", ".join(f"H={h}:{lp[str(h)]['mse']:.4f}" for h in horizons) + ft_str,
                flush=True,
            )

            del adapter
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        save_json_atomic(output_dir / "sota_results.json", all_results)
        generate_reports(all_results, datasets, all_models, horizons, output_dir, run_finetune)

    print(f"[SOTA LTSF v2] ALL COMPLETE in {time.perf_counter() - t_global:.1f}s -> {output_dir}", flush=True)
    return all_results


if __name__ == "__main__":
    main()
