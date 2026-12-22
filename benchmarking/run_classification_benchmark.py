from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarking.adapters import SSLAdapter, build_adapter
from benchmarking.seeding import make_generator, seed_everything
from benchmarking.data_classification import (
    CLS_DATA_ROOT,
    UEA_10_DATASETS,
    UEATensorDataset,
    load_uea_dataset,
)

MODEL_DISPLAY = {
    "dynastate_v1_7": "DynaState-JEPA v1.7 (Ours)",
    "dynastate_v1_8": "DynaState-JEPA v1.8 (Ours)",
    "dynastate_v2_0": "DynaState-JEPA v2.0 (Ours)",
    "dynastate_v1_9": "DynaState-JEPA v1.9 (Ours)",
    "dynastate_v1_6": "DynaState-JEPA v1.6",
    "dynastate_v1_5": "DynaState-JEPA v1.5",
    "shufflemtm": "ShuffleMTM",
    "tsjepa": "TS-JEPA",
    "tfc": "TF-C",
    "ts2vec": "TS2Vec",
}


def set_seed(seed: int) -> None:
    seed_everything(seed)


def _pretrain_ssl_on_uea(
    adapter: SSLAdapter,
    x_train: np.ndarray,
    device: torch.device,
    *,
    steps: int = 400,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    n_tr, _, C = x_train.shape
    eff_bs = min(batch_size, max(4, n_tr // 2))
    if C > 100:
        eff_bs = min(eff_bs, 8)
    elif C > 32:
        eff_bs = min(eff_bs, 16)

    ds = UEATensorDataset(x_train, np.zeros(n_tr, dtype=np.int64))
    loader = DataLoader(ds, batch_size=eff_bs, shuffle=True, drop_last=False, generator=make_generator(seed))
    return adapter.pretrain(loader, None, steps=steps, device=device, lr=lr)


@torch.no_grad()
def _extract_global_features(
    adapter: SSLAdapter,
    x: np.ndarray,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    adapter.to(device).eval()
    C = x.shape[2]
    eff_bs = min(batch_size, 8 if C > 200 else (16 if C > 64 else 32))
    feats: List[np.ndarray] = []
    for i in range(0, len(x), eff_bs):
        xb = torch.from_numpy(np.ascontiguousarray(x[i : i + eff_bs], dtype=np.float32)).to(device)
        out = adapter.encode(xb, visible_idx=None)
        g = out["global_repr"].detach().cpu().numpy().astype(np.float64)
        feats.append(np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0))
    return np.concatenate(feats, axis=0)


def _eval_linear_probe(
    tr_x: np.ndarray,
    tr_y: np.ndarray,
    te_x: np.ndarray,
    te_y: np.ndarray,
    seed: int = 42,
) -> Dict[str, float]:
    """Standard UEA / TS2Vec Linear Probing with train-only CV over C (zero test leakage)."""
    scaler = StandardScaler().fit(tr_x)
    tr_xs = np.nan_to_num(scaler.transform(tr_x), nan=0.0, posinf=0.0, neginf=0.0)
    te_xs = np.nan_to_num(scaler.transform(te_x), nan=0.0, posinf=0.0, neginf=0.0)

    _, counts = np.unique(tr_y, return_counts=True)
    n_splits = int(min(5, counts.min()))
    c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]

    best_c = 1.0
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        best_score = -1.0
        for c_val in c_grid:
            fold_accs = []
            for tr_i, va_i in skf.split(tr_xs, tr_y):
                clf = LogisticRegression(C=c_val, max_iter=500, random_state=seed)
                clf.fit(tr_xs[tr_i], tr_y[tr_i])
                fold_accs.append(accuracy_score(tr_y[va_i], clf.predict(tr_xs[va_i])))
            mean_acc = float(np.mean(fold_accs))
            if mean_acc > best_score:
                best_score = mean_acc
                best_c = c_val

    clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
    clf.fit(tr_xs, tr_y)
    pred = clf.predict(te_xs)
    return {
        "accuracy": float(accuracy_score(te_y, pred)),
        "macro_precision": float(precision_score(te_y, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(te_y, pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(te_y, pred, average="macro", zero_division=0)),
        "best_c": float(best_c),
    }


def _eval_finetune_classification(
    adapter: SSLAdapter,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    device: torch.device,
    *,
    freeze_epochs: int = 3,
    finetune_epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, float]:
    """End-to-End Fine-Tuning on official UEA train split (Linear head on global_repr)."""
    adapter.to(device)
    C = x_train.shape[2]
    eff_bs = min(batch_size, max(4, len(x_train) // 4))
    if C > 200:
        eff_bs = min(eff_bs, 8)
    elif C > 64:
        eff_bs = min(eff_bs, 16)

    # Probe global_repr dim and fit train-only feature standardization (no test leakage; avoids per-sample LayerNorm collapse)
    tr_loader = DataLoader(
        UEATensorDataset(x_train, y_train),
        batch_size=eff_bs,
        shuffle=True,
        drop_last=False,
        generator=make_generator(seed),
    )
    te_loader = DataLoader(UEATensorDataset(x_test, y_test), batch_size=eff_bs, shuffle=False, drop_last=False)

    with torch.no_grad():
        adapter.eval()
        tr_init = []
        for xb, _ in DataLoader(UEATensorDataset(x_train, y_train), batch_size=eff_bs, shuffle=False):
            g0 = adapter.encode_for_classification(xb.to(device)).float()
            tr_init.append(torch.nan_to_num(g0, nan=0.0, posinf=0.0, neginf=0.0))
        tr_cat = torch.cat(tr_init, dim=0)
        d_global = int(tr_cat.shape[-1])
        feat_mu = tr_cat.mean(dim=0, keepdim=True)
        feat_sd = tr_cat.std(dim=0, unbiased=False, keepdim=True).clamp_min(0.1)

    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_global, num_classes)).to(device)
    criterion = nn.CrossEntropyLoss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Phase 1: freeze backbone, train standardized linear head
    orig_req_grad = {id(p): p.requires_grad for p in adapter.model.parameters()}
    for p in adapter.model.parameters():
        p.requires_grad_(False)
    opt_head = torch.optim.AdamW(head.parameters(), lr=lr * 2.0, weight_decay=1e-2)
    for _ in range(max(freeze_epochs, 5)):
        adapter.eval()
        head.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt_head.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                with torch.no_grad():
                    g = adapter.encode_for_classification(xb).float()
                g = torch.nan_to_num((g - feat_mu) / feat_sd, nan=0.0, posinf=10.0, neginf=-10.0)
                logits = head(g)
                loss = criterion(logits, yb)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.step(opt_head)
                scaler.update()

    # Phase 2: unfreeze online backbone with true end-to-end gradients and gentle differential lr
    for p in adapter.model.parameters():
        p.requires_grad_(orig_req_grad.get(id(p), True))
    backbone_params = [p for p in adapter.backbone_parameters() if p.requires_grad]
    opt_ft = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.05, "weight_decay": 1e-2},
            {"params": head.parameters(), "lr": lr * 0.5, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=max(1, finetune_epochs), eta_min=1e-5)
    for _ in range(finetune_epochs):
        adapter.train_mode()
        head.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt_ft.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                g = adapter.encode_for_classification(xb).float()
                g = torch.nan_to_num((g - feat_mu) / feat_sd, nan=0.0, posinf=10.0, neginf=-10.0)
                logits = head(g)
                loss = criterion(logits, yb)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt_ft)
                torch.nn.utils.clip_grad_norm_(backbone_params + list(head.parameters()), 1.0)
                scaler.step(opt_ft)
                scaler.update()
        sched.step()

    # Evaluate on official test split
    adapter.eval()
    head.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in te_loader:
            xb = xb.to(device)
            g = adapter.encode_for_classification(xb).float()
            g = torch.nan_to_num((g - feat_mu) / feat_sd, nan=0.0, posinf=10.0, neginf=-10.0)
            logits = head(g)
            preds.append(logits.argmax(dim=-1).cpu().numpy())
    y_pred = np.concatenate(preds, axis=0)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    }


def _render_cls_markdown(results: Dict[str, Any], datasets: List[str], models: List[str]) -> str:
    lines = [
        "# Standard Multivariate Time-Series Classification Benchmark (UEA 10 Archive)",
        "",
        "## 1. Frozen Linear Probing (Accuracy ↑ / Macro-F1 ↑)",
        "",
        "| Dataset | C / L / Classes | " + " | ".join(MODEL_DISPLAY.get(m, m) for m in models) + " |",
        "|---|---|" + "|".join(["---:"] * len(models)) + "|",
    ]
    lp_accs: Dict[str, List[float]] = {m: [] for m in models}
    ft_accs: Dict[str, List[float]] = {m: [] for m in models}

    for ds in datasets:
        meta = results.get("datasets", {}).get(ds, {})
        info = f"{meta.get('num_channels', '?')} / {meta.get('seq_len', '?')} / {meta.get('num_classes', '?')}"
        row = [ds, info]
        for m in models:
            r = results.get("runs", {}).get(f"{ds}__{m}", {}).get("linear_probe")
            if r:
                lp_accs[m].append(r["accuracy"])
                row.append(f"{r['accuracy']*100:.2f}% / {r['macro_f1']*100:.2f}%")
            else:
                row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    avg_row = ["**Average Accuracy**", "—"]
    for m in models:
        avg_row.append(f"**{np.mean(lp_accs[m])*100:.2f}%**" if lp_accs[m] else "—")
    lines.append("| " + " | ".join(avg_row) + " |")
    lines.append("")

    lines.extend([
        "## 2. End-to-End Fine-Tuning (Accuracy ↑ / Macro-F1 ↑)",
        "",
        "| Dataset | C / L / Classes | " + " | ".join(MODEL_DISPLAY.get(m, m) for m in models) + " |",
        "|---|---|" + "|".join(["---:"] * len(models)) + "|",
    ])
    for ds in datasets:
        meta = results.get("datasets", {}).get(ds, {})
        info = f"{meta.get('num_channels', '?')} / {meta.get('seq_len', '?')} / {meta.get('num_classes', '?')}"
        row = [ds, info]
        for m in models:
            r = results.get("runs", {}).get(f"{ds}__{m}", {}).get("finetune")
            if r:
                ft_accs[m].append(r["accuracy"])
                row.append(f"{r['accuracy']*100:.2f}% / {r['macro_f1']*100:.2f}%")
            else:
                row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    avg_ft = ["**Average Accuracy**", "—"]
    for m in models:
        avg_ft.append(f"**{np.mean(ft_accs[m])*100:.2f}%**" if ft_accs[m] else "—")
    lines.append("| " + " | ".join(avg_ft) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standard UEA Multivariate Classification Benchmark")
    parser.add_argument("--config", type=str, default="benchmarking/configs/classification_uea10.yaml")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=str, default="benchmarking/results_cls_uea10")
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--models", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    datasets = args.datasets.split(",") if args.datasets else list(cfg.get("datasets", UEA_10_DATASETS))
    models = args.models.split(",") if args.models else list(cfg.get("ssl_models", list(MODEL_DISPLAY.keys())))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    tr_cfg = cfg.get("training", {})
    model_cfgs = cfg.get("model_configs", {})

    pretrain_steps = 5 if args.quick else int(tr_cfg.get("pretrain_steps", 400))
    freeze_epochs = 1 if args.quick else int(tr_cfg.get("freeze_epochs", 3))
    finetune_epochs = 2 if args.quick else int(tr_cfg.get("finetune_epochs", 12))
    batch_size = 8 if args.quick else int(tr_cfg.get("batch_size", 32))
    lr = float(tr_cfg.get("lr", 1e-3))

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[UEA CLS] device={device} quick={args.quick} resume={args.resume}")
    print(f"[UEA CLS] datasets={datasets}")
    print(f"[UEA CLS] models={models}")

    all_results: Dict[str, Any] = {"datasets": {}, "runs": {}}
    t_all = time.perf_counter()

    for ds_name in datasets:
        bundle = load_uea_dataset(ds_name, root=CLS_DATA_ROOT)
        x_train = bundle["x_train"]
        y_train = bundle["y_train"]
        x_test = bundle["x_test"]
        y_test = bundle["y_test"]
        if args.quick:
            x_train, y_train = x_train[:64], y_train[:64]
            x_test, y_test = x_test[:32], y_test[:32]
        seq_len = int(bundle["seq_len"])
        num_channels = int(bundle["num_channels"])
        num_classes = int(bundle["num_classes"])
        all_results["datasets"][ds_name] = {
            "num_channels": num_channels,
            "seq_len": seq_len,
            "num_classes": num_classes,
            "train_size": int(len(x_train)),
            "test_size": int(len(x_test)),
        }

        for m_name in models:
            run_key = f"{ds_name}__{m_name}"
            run_path = runs_dir / f"{run_key}.json"
            if args.resume and run_path.exists():
                all_results["runs"][run_key] = json.loads(run_path.read_text(encoding="utf-8"))
                print(f"  [SKIP-RESUME] {ds_name} / {m_name}")
                continue

            set_seed(seed)
            t0 = time.perf_counter()
            print(f"  [RUN] {ds_name} (N={len(x_train)}/{len(x_test)}, C={num_channels}, L={seq_len}, K={num_classes}) / {m_name}")
            adapter = build_adapter(
                m_name, num_channels=num_channels, context_len=seq_len, config=model_cfgs.get(m_name, {}), seed=seed
            )
            pt_info = _pretrain_ssl_on_uea(
                adapter, x_train, device, steps=pretrain_steps, batch_size=batch_size, lr=lr, seed=seed
            )
            tr_feat = _extract_global_features(adapter, x_train, device, batch_size=batch_size)
            te_feat = _extract_global_features(adapter, x_test, device, batch_size=batch_size)
            set_seed(seed + 1)
            lp_res = _eval_linear_probe(tr_feat, y_train, te_feat, y_test, seed=seed)
            set_seed(seed + 2)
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
            elapsed = time.perf_counter() - t0
            record = {
                "dataset": ds_name,
                "model": m_name,
                "num_channels": num_channels,
                "seq_len": seq_len,
                "num_classes": num_classes,
                "pretrain": pt_info,
                "linear_probe": lp_res,
                "finetune": ft_res,
                "elapsed_seconds": float(elapsed),
            }
            run_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            all_results["runs"][run_key] = record
            print(
                f"  [DONE] {ds_name} / {m_name} in {elapsed:.1f}s | "
                f"LP Acc={lp_res['accuracy']*100:.2f}% (F1={lp_res['macro_f1']*100:.2f}%) | "
                f"FT Acc={ft_res['accuracy']*100:.2f}% (F1={ft_res['macro_f1']*100:.2f}%)"
            )
            del adapter
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Write incremental summary
            (out_dir / "cls_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
            (out_dir / "cls_summary.md").write_text(
                _render_cls_markdown(all_results, datasets, models), encoding="utf-8"
            )

    (out_dir / "cls_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (out_dir / "cls_summary.md").write_text(_render_cls_markdown(all_results, datasets, models), encoding="utf-8")
    print(f"[UEA CLS] ALL COMPLETE in {time.perf_counter() - t_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
