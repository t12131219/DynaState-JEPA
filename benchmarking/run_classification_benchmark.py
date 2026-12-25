from __future__ import annotations

import argparse
import copy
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
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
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
    "dynastate_v2_0": "DynaState-JEPA v2.0",
    "dynastate_v2_1": "DynaState-JEPA v2.1 (Ours)",
    "dynastate_v2_1_random": "DynaState v2.1 (Random Init)",
    "dynastate_v2_2": "DynaState-JEPA v2.2 (Ours)",
    "dynastate_v2_2_random": "DynaState v2.2 (Random Init)",
    "dynastate_v1_9": "DynaState-JEPA v1.9 (Ours)",
    "dynastate_v1_6": "DynaState-JEPA v1.6",
    "dynastate_v1_5": "DynaState-JEPA v1.5",
    "shufflemtm": "ShuffleMTM",
    "timesiam": "TimeSiam",
    "tsjepa": "TS-JEPA",
    "tsjepa_random": "TS-JEPA (Random Init)",
    "tfc": "TF-C",
    "ts2vec": "TS2Vec",
}


def _compute_raw_scale_summary(x: np.ndarray) -> np.ndarray:
    """4-D permutation-invariant per-sample scale summary asinh(mu_mean, mu_std, log_sd_mean, log_sd_std)."""
    xf = x.astype(np.float64)
    mu = xf.mean(axis=1)  # (N, C)
    sd = np.sqrt(np.maximum(xf.var(axis=1), 1e-10))  # (N, C)
    log_sd = np.log(np.maximum(sd, 1e-5))
    raw = np.stack(
        (mu.mean(axis=-1), mu.std(axis=-1), log_sd.mean(axis=-1), log_sd.std(axis=-1)),
        axis=-1,
    )
    return np.arcsinh(np.clip(raw, -1e3, 1e3))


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
    freeze_epochs: int = 4,
    finetune_epochs: int = 15,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 4,
    seed: int = 42,
) -> Dict[str, float]:
    """End-to-End Fine-Tuning on official UEA train split with learnable LayerNorm & val early stopping."""
    adapter.to(device)
    C = x_train.shape[2]

    # Carve out a stratified 20% validation split for leak-free early stopping whenever feasible
    _, counts = np.unique(y_train, return_counts=True)
    if len(x_train) >= 20 and counts.min() >= 2:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        tr_idx, va_idx = next(sss.split(x_train, y_train))
        x_tr, y_tr = x_train[tr_idx], y_train[tr_idx]
        x_va, y_va = x_train[va_idx], y_train[va_idx]
    else:
        x_tr, y_tr = x_train, y_train
        x_va, y_va = x_train, y_train

    eff_bs = min(batch_size, max(4, len(x_tr) // 4))
    if C > 200:
        eff_bs = min(eff_bs, 8)
    elif C > 64:
        eff_bs = min(eff_bs, 16)

    tr_loader = DataLoader(
        UEATensorDataset(x_tr, y_tr),
        batch_size=eff_bs,
        shuffle=True,
        drop_last=False,
        generator=make_generator(seed),
    )
    va_loader = DataLoader(UEATensorDataset(x_va, y_va), batch_size=eff_bs, shuffle=False, drop_last=False)
    te_loader = DataLoader(UEATensorDataset(x_test, y_test), batch_size=eff_bs, shuffle=False, drop_last=False)

    with torch.no_grad():
        adapter.eval()
        xb0 = torch.from_numpy(np.ascontiguousarray(x_tr[: min(4, len(x_tr))], dtype=np.float32)).to(device)
        d_global = int(adapter.encode_for_classification(xb0).shape[-1])

    # Learnable LayerNorm eliminates Phase-2 stale feat_mu/feat_sd covariate shift collapse
    head = nn.Sequential(nn.LayerNorm(d_global), nn.Dropout(0.2), nn.Linear(d_global, num_classes)).to(device)
    criterion = nn.CrossEntropyLoss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    @torch.no_grad()
    def _eval_loss_acc(loader: DataLoader) -> tuple[float, float]:
        adapter.eval()
        head.eval()
        tot_loss, n_tot, n_ok = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            g = torch.nan_to_num(adapter.encode_for_classification(xb).float(), nan=0.0, posinf=10.0, neginf=-10.0)
            logits = head(g)
            tot_loss += float(criterion(logits, yb).item()) * len(yb)
            n_ok += int((logits.argmax(dim=-1) == yb).sum().item())
            n_tot += len(yb)
        return tot_loss / max(1, n_tot), n_ok / max(1, n_tot)

    # Phase 1: freeze backbone, train head + LayerNorm
    orig_req_grad = {id(p): p.requires_grad for p in adapter.model.parameters()}
    for p in adapter.model.parameters():
        p.requires_grad_(False)
    opt_head = torch.optim.AdamW(head.parameters(), lr=lr * 2.0, weight_decay=1e-2)
    best_val_loss = float("inf")
    best_head_state = copy.deepcopy(head.state_dict())
    best_backbone_state = adapter.snapshot_weights()
    for _ in range(max(freeze_epochs, 5)):
        adapter.eval()
        head.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt_head.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                with torch.no_grad():
                    g = adapter.encode_for_classification(xb).float()
                g = torch.nan_to_num(g, nan=0.0, posinf=10.0, neginf=-10.0)
                logits = head(g)
                loss = criterion(logits, yb)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.step(opt_head)
                scaler.update()
        vloss, _ = _eval_loss_acc(va_loader)
        if vloss < best_val_loss:
            best_val_loss = vloss
            best_head_state = copy.deepcopy(head.state_dict())

    head.load_state_dict(best_head_state)

    # Phase 2: unfreeze online backbone with true end-to-end gradients, warmup + cosine & val early stopping
    for p in adapter.model.parameters():
        p.requires_grad_(orig_req_grad.get(id(p), True))
    backbone_params = [p for p in adapter.backbone_parameters() if p.requires_grad]
    opt_ft = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.1, "weight_decay": 1e-2},
            {"params": head.parameters(), "lr": lr * 0.5, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_ft, T_max=max(1, finetune_epochs), eta_min=1e-5)
    no_improve = 0
    for _ in range(finetune_epochs):
        adapter.train_mode()
        head.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt_ft.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                g = torch.nan_to_num(adapter.encode_for_classification(xb).float(), nan=0.0, posinf=10.0, neginf=-10.0)
                logits = head(g)
                loss = criterion(logits, yb)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt_ft)
                torch.nn.utils.clip_grad_norm_(backbone_params + list(head.parameters()), 1.0)
                scaler.step(opt_ft)
                scaler.update()
        sched.step()
        vloss, _ = _eval_loss_acc(va_loader)
        if vloss < best_val_loss - 1e-5:
            best_val_loss = vloss
            best_head_state = copy.deepcopy(head.state_dict())
            best_backbone_state = adapter.snapshot_weights()
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break

    adapter.restore_weights(best_backbone_state)
    adapter.to(device).eval()
    head.load_state_dict(best_head_state)
    head.eval()
    preds: List[np.ndarray] = []
    with torch.no_grad():
        for xb, _ in te_loader:
            xb = xb.to(device)
            g = torch.nan_to_num(adapter.encode_for_classification(xb).float(), nan=0.0, posinf=10.0, neginf=-10.0)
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

    # Table 3: Equal-Readout Control (All models WITH symmetric 4-D scale_summary vs Pure Neural WITHOUT scale_summary)
    has_eq = any("linear_probe_equal_scale" in v for v in results.get("runs", {}).values())
    if has_eq:
        lines.extend([
            "## 3. Equal-Readout Control (LP Accuracy ↑: Symmetric +Scale / Pure Neural -Scale)",
            "",
            "| Dataset | " + " | ".join(MODEL_DISPLAY.get(m, m) for m in models) + " |",
            "|---|" + "|".join(["---:"] * len(models)) + "|",
        ])
        eq_s: Dict[str, List[float]] = {m: [] for m in models}
        eq_n: Dict[str, List[float]] = {m: [] for m in models}
        for ds in datasets:
            row = [ds]
            for m in models:
                rec = results.get("runs", {}).get(f"{ds}__{m}", {})
                rs = rec.get("linear_probe_equal_scale")
                rn = rec.get("linear_probe_pure_neural")
                if rs and rn:
                    eq_s[m].append(rs["accuracy"])
                    eq_n[m].append(rn["accuracy"])
                    row.append(f"{rs['accuracy']*100:.2f}% / {rn['accuracy']*100:.2f}%")
                else:
                    row.append("—")
            lines.append("| " + " | ".join(row) + " |")
        avg_eq = ["**Average (+Scale / Pure Neural)**"]
        for m in models:
            if eq_s[m]:
                avg_eq.append(f"**{np.mean(eq_s[m])*100:.2f}% / {np.mean(eq_n[m])*100:.2f}%**")
            else:
                avg_eq.append("—")
        lines.append("| " + " | ".join(avg_eq) + " |")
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
    parser.add_argument("--save-checkpoints", action="store_true")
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
    ckpt_dir = out_dir / "checkpoints"
    if args.save_checkpoints:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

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
            rng_q = np.random.default_rng(seed)
            tr_idx = rng_q.permutation(len(x_train))[: min(64, len(x_train))]
            te_idx = rng_q.permutation(len(x_test))[: min(32, len(x_test))]
            x_train, y_train = x_train[tr_idx], y_train[tr_idx]
            x_test, y_test = x_test[te_idx], y_test[te_idx]
        tr_scale = _compute_raw_scale_summary(x_train)
        te_scale = _compute_raw_scale_summary(x_test)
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
            m_cfg = dict(model_cfgs.get(m_name, {}))
            adapter = build_adapter(
                m_name, num_channels=num_channels, context_len=seq_len, config=m_cfg, seed=seed
            )
            pt_info = _pretrain_ssl_on_uea(
                adapter, x_train, device, steps=pretrain_steps, batch_size=batch_size, lr=lr, seed=seed
            )
            if args.save_checkpoints:
                torch.save(
                    {
                        "model_name": m_name,
                        "dataset": ds_name,
                        "num_channels": num_channels,
                        "seq_len": seq_len,
                        "model_cfg": m_cfg,
                        "seed": seed,
                        "state_dict": adapter.snapshot_weights(),
                    },
                    ckpt_dir / f"{ds_name}__{m_name}.pt",
                )
            tr_feat = _extract_global_features(adapter, x_train, device, batch_size=batch_size)
            te_feat = _extract_global_features(adapter, x_test, device, batch_size=batch_size)
            set_seed(seed + 1)
            lp_res = _eval_linear_probe(tr_feat, y_train, te_feat, y_test, seed=seed)
            # Equal-Readout Control: (1) symmetric +scale_summary for all models, (2) pure neural without scale_summary
            has_builtin_scale = m_name.startswith("dynastate_v1_6") or m_name.startswith("dynastate_v1_7") or m_name.startswith("dynastate_v1_8") or m_name.startswith("dynastate_v1_9") or m_name.startswith("dynastate_v2_")
            if has_builtin_scale and tr_feat.shape[1] > 4:
                tr_pure, te_pure = tr_feat[:, :-4], te_feat[:, :-4]
                tr_with_scale, te_with_scale = tr_feat, te_feat
                lp_eq_scale = lp_res
                lp_pure_neural = _eval_linear_probe(tr_pure, y_train, te_pure, y_test, seed=seed)
            else:
                tr_with_scale = np.concatenate([tr_feat, tr_scale], axis=1)
                te_with_scale = np.concatenate([te_feat, te_scale], axis=1)
                lp_pure_neural = lp_res
                lp_eq_scale = _eval_linear_probe(tr_with_scale, y_train, te_with_scale, y_test, seed=seed)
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
                "linear_probe_equal_scale": lp_eq_scale,
                "linear_probe_pure_neural": lp_pure_neural,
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
