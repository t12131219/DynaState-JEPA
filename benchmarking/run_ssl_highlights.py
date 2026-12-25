#!/usr/bin/env python3
"""P1 Top-Venue SSL Highlights & 4-D Pareto Frontier Runner (Protocol v8).

Suites:
  1. Low-Label Efficiency (5% / 10% / 20% / 100%) on LTSF (ETTh1, weather) & UEA (4 key sets)
  2. Cross-Domain & Cross-Channel-Count Transfer (ETTh2->ETTh1, ETTh1->ETTh2, weather(21)->ETTh1(7), electricity(321)->ETTh2(7))
  3. Multi-Step Autoregressive Rollout Stability (K in {1, 2, 4, 8, 16}, aligned with TS-JEPA Fig. 3)
  4. 4-Dimensional Pareto Frontier Table (LTSF x UEA x Native MTSAD x World-Model Moat)
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedShuffleSplit
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (_PROJECT_ROOT / "src", _PROJECT_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmarking.adapters import SSLAdapter, build_adapter
from benchmarking.data import DATASET_REGISTRY, build_dataset, make_pretrain_loaders
from benchmarking.data_classification import CLS_DATA_ROOT, load_uea_dataset
from benchmarking.evaluators import (
    FlattenForecastHead,
    _eval_streaming_mse_mae,
    _extract_frozen_cache,
    _fit_cached_linear_probe,
    _unpack_batch,
    evaluate_track_b_ssl,
)
from benchmarking.run_classification_benchmark import (
    _eval_linear_probe,
    _extract_global_features,
    _pretrain_ssl_on_uea,
)
from benchmarking.seeding import seed_everything
from dynastate_jepa.eval.downstream import DLinear


def _load_or_pretrain_ltsf(
    model_name: str,
    dataset_name: str,
    target_num_channels: int,
    cfg: Dict[str, Any],
    device: torch.device,
    *,
    ckpt_dir: Optional[Path],
    seed: int,
    quick: bool,
) -> SSLAdapter:
    context_len = int(cfg.get("context_len", 336))
    model_cfg = dict(cfg.get("model_configs", {}).get(model_name, {}))
    adapter = build_adapter(
        model_name, num_channels=target_num_channels, context_len=context_len, config=model_cfg, seed=seed
    )
    ckpt_path = (ckpt_dir / f"{dataset_name}__{model_name}.pt") if ckpt_dir is not None else None
    if ckpt_path is not None and ckpt_path.exists():
        blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        adapter.restore_weights(blob["state_dict"])
        adapter.to(device).eval()
        return adapter

    # Pretrain on source dataset if checkpoint not found
    tr_cfg = cfg.get("training", {})
    high_ch = dataset_name in ("electricity", "traffic")
    steps = 3 if quick else int(tr_cfg.get("high_channel_steps" if high_ch else "pretrain_steps", 1500))
    batch_size = int(tr_cfg.get("batch_size", 64))
    lr = float(tr_cfg.get("lr", 1e-3))
    seed_everything(seed)
    tr_loader, va_loader, spec = make_pretrain_loaders(
        dataset_name, context_len=context_len, batch_size=batch_size, seed=seed, quick=quick
    )
    src_adapter = build_adapter(
        model_name, num_channels=spec.num_channels, context_len=context_len, config=model_cfg, seed=seed
    )
    src_adapter.pretrain(tr_loader, va_loader, steps=steps, device=device, lr=lr)
    adapter.restore_weights(src_adapter.snapshot_weights())
    adapter.to(device).eval()
    return adapter


def _eval_dlinear_subset(
    dataset_name: str,
    horizons: Sequence[int],
    label_frac: float,
    device: torch.device,
    *,
    context_len: int = 336,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, Dict[str, float]]:
    max_h = max(horizons)
    full_tr = build_dataset(dataset_name, "train", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=64 if quick else 8192)
    va_ds = build_dataset(dataset_name, "val", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else 1024)
    te_ds = build_dataset(dataset_name, "test", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else None)

    n_keep = max(8, int(round(len(full_tr) * label_frac)))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(full_tr), size=min(n_keep, len(full_tr)), replace=False).tolist()
    tr_ds = Subset(full_tr, idx)
    num_channels = full_tr[0][0].size(-1)
    bs = 8 if quick else 64
    epochs = 2 if quick else 15
    tr_loader = DataLoader(tr_ds, batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(seed))
    va_loader = DataLoader(va_ds, batch_size=bs, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=bs, shuffle=False)

    out: Dict[str, Dict[str, float]] = {}
    for h in horizons:
        torch.manual_seed(seed)
        model = DLinear(context_len, h, num_channels, use_revin=False).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        best_val, best_state = float("inf"), copy.deepcopy(model.state_dict())
        for _ in range(epochs):
            model.train()
            for batch in tr_loader:
                x, y = _unpack_batch(batch)
                x = x.to(device, dtype=torch.float32)
                y = y[:, :h, :].to(device, dtype=torch.float32)
                opt.zero_grad(set_to_none=True)
                F.mse_loss(model(x), y).backward()
                opt.step()
            sched.step()
            model.eval()
            v_sq, v_cnt = 0.0, 0
            with torch.no_grad():
                for batch in va_loader:
                    x, y = _unpack_batch(batch)
                    err = model(x.to(device, dtype=torch.float32)) - y[:, :h, :].to(device, dtype=torch.float32)
                    v_sq += float(err.square().sum().item())
                    v_cnt += int(err.numel())
            if v_sq / max(1, v_cnt) < best_val:
                best_val = v_sq / max(1, v_cnt)
                best_state = copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        model.eval()
        sq, ab, cnt = 0.0, 0.0, 0
        with torch.no_grad():
            for batch in te_loader:
                x, y = _unpack_batch(batch)
                err = model(x.to(device, dtype=torch.float32)) - y[:, :h, :].to(device, dtype=torch.float32)
                sq += float(err.square().sum().item())
                ab += float(err.abs().sum().item())
                cnt += int(err.numel())
        out[str(h)] = {"mse": sq / max(1, cnt), "mae": ab / max(1, cnt)}
    return out


def run_low_label_ltsf(
    cfg: Dict[str, Any],
    device: torch.device,
    *,
    ckpt_dir: Optional[Path],
    seed: int,
    quick: bool,
) -> Dict[str, Any]:
    datasets = ["ETTh1"] if quick else ["ETTh1", "weather"]
    models = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "shufflemtm"]
    fracs = [0.10, 1.0] if quick else [0.05, 0.10, 0.20, 1.0]
    horizons = [96] if quick else [96, 336]
    context_len = int(cfg.get("context_len", 336))
    results: Dict[str, Any] = {}

    for ds in datasets:
        results[ds] = {}
        max_h = max(horizons)
        full_tr = build_dataset(ds, "train", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=64 if quick else 8192)
        va_ds = build_dataset(ds, "val", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else 1024)
        te_ds = build_dataset(ds, "test", context_len=context_len, horizon=max_h, stride=1, seed=seed, max_windows=24 if quick else None)
        num_channels = full_tr[0][0].size(-1)
        bs = 8 if quick else 64

        for m in models:
            adapter = _load_or_pretrain_ltsf(m, ds, num_channels, cfg, device, ckpt_dir=ckpt_dir, seed=seed, quick=quick)
            tr_cache = _extract_frozen_cache(adapter, full_tr, device, bs)
            va_cache = _extract_frozen_cache(adapter, va_ds, device, bs)
            te_cache = _extract_frozen_cache(adapter, te_ds, device, bs)
            n_total = tr_cache[0].size(0)
            results[ds][m] = {}
            for frac in fracs:
                n_keep = max(8, int(round(n_total * frac)))
                rng = np.random.default_rng(seed)
                idx = torch.as_tensor(rng.choice(n_total, size=min(n_keep, n_total), replace=False), dtype=torch.long)
                sub_cache = (tr_cache[0][idx], tr_cache[1][idx], tr_cache[2][idx], tr_cache[3][idx])
                h_res = {}
                for h in horizons:
                    h_res[str(h)] = _fit_cached_linear_probe(
                        sub_cache, va_cache, te_cache, horizon=h, device=device,
                        epochs=2 if quick else 12, batch_size=bs, seed=seed,
                    )
                results[ds][m][f"{int(frac * 100)}pct"] = h_res
            del adapter
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results[ds]["dlinear"] = {}
        for frac in fracs:
            results[ds]["dlinear"][f"{int(frac * 100)}pct"] = _eval_dlinear_subset(
                ds, horizons, frac, device, context_len=context_len, seed=seed, quick=quick
            )
    return results


def run_low_label_uea(
    cls_cfg: Dict[str, Any],
    device: torch.device,
    *,
    cls_ckpt_dir: Optional[Path],
    seed: int,
    quick: bool,
) -> Dict[str, Any]:
    datasets = ["EthanolConcentration"] if quick else [
        "EthanolConcentration", "FaceDetection", "SpokenArabicDigits", "UWaveGestureLibrary"
    ]
    models = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "shufflemtm"]
    fracs = [0.10, 1.0] if quick else [0.05, 0.10, 0.20, 1.0]
    tr_cfg = cls_cfg.get("training", {})
    steps = 5 if quick else int(tr_cfg.get("pretrain_steps", 800))
    bs = 8 if quick else int(tr_cfg.get("batch_size", 32))
    lr = float(tr_cfg.get("lr", 1e-3))
    results: Dict[str, Any] = {}

    for ds_name in datasets:
        bundle = load_uea_dataset(ds_name, root=CLS_DATA_ROOT)
        x_train, y_train = bundle["x_train"], bundle["y_train"]
        x_test, y_test = bundle["x_test"], bundle["y_test"]
        if quick:
            rng_q = np.random.default_rng(seed)
            tr_i = rng_q.permutation(len(x_train))[: min(64, len(x_train))]
            te_i = rng_q.permutation(len(x_test))[: min(32, len(x_test))]
            x_train, y_train = x_train[tr_i], y_train[tr_i]
            x_test, y_test = x_test[te_i], y_test[te_i]
        seq_len, num_channels = int(bundle["seq_len"]), int(bundle["num_channels"])
        results[ds_name] = {}

        for m in models:
            m_cfg = dict(cls_cfg.get("model_configs", {}).get(m, {}))
            adapter = build_adapter(m, num_channels=num_channels, context_len=seq_len, config=m_cfg, seed=seed)
            ckpt_p = (cls_ckpt_dir / f"{ds_name}__{m}.pt") if cls_ckpt_dir is not None else None
            if ckpt_p is not None and ckpt_p.exists():
                blob = torch.load(ckpt_p, map_location="cpu", weights_only=False)
                adapter.restore_weights(blob["state_dict"])
                adapter.to(device).eval()
            else:
                seed_everything(seed)
                _pretrain_ssl_on_uea(adapter, x_train, device, steps=steps, batch_size=bs, lr=lr, seed=seed)

            tr_feat = _extract_global_features(adapter, x_train, device, batch_size=bs)
            te_feat = _extract_global_features(adapter, x_test, device, batch_size=bs)
            results[ds_name][m] = {}
            for frac in fracs:
                if frac >= 0.999:
                    sub_idx = np.arange(len(y_train))
                else:
                    n_classes = len(np.unique(y_train))
                    n_keep = max(n_classes * 2, int(round(len(y_train) * frac)))
                    n_keep = min(n_keep, len(y_train) - 1)
                    try:
                        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_keep, random_state=seed)
                        sub_idx, _ = next(sss.split(tr_feat, y_train))
                    except ValueError:
                        rng = np.random.default_rng(seed)
                        sub_idx = rng.choice(len(y_train), size=n_keep, replace=False)
                results[ds_name][m][f"{int(frac * 100)}pct"] = _eval_linear_probe(
                    tr_feat[sub_idx], y_train[sub_idx], te_feat, y_test, seed=seed
                )
            del adapter
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def run_cross_domain_transfer(
    cfg: Dict[str, Any],
    device: torch.device,
    *,
    ckpt_dir: Optional[Path],
    seed: int,
    quick: bool,
) -> Dict[str, Any]:
    pairs: List[Tuple[str, str]] = (
        [("weather", "ETTh1")] if quick
        else [("ETTh2", "ETTh1"), ("ETTh1", "ETTh2"), ("weather", "ETTh1"), ("electricity", "ETTh2")]
    )
    models = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "shufflemtm"]
    horizons = [96] if quick else [96, 336]
    context_len = int(cfg.get("context_len", 336))
    tr_cfg = cfg.get("training", {})
    results: Dict[str, Any] = {}

    for src_ds, tgt_ds in pairs:
        pair_key = f"{src_ds}_to_{tgt_ds}"
        results[pair_key] = {}
        tgt_probe = build_dataset(tgt_ds, "train", context_len=context_len, horizon=max(horizons), stride=1, seed=seed, max_windows=16)
        tgt_c = tgt_probe[0][0].size(-1)
        for m in models:
            adapter = _load_or_pretrain_ltsf(m, src_ds, tgt_c, cfg, device, ckpt_dir=ckpt_dir, seed=seed, quick=quick)
            seed_everything(seed + 2)
            tb = evaluate_track_b_ssl(
                adapter,
                tgt_ds,
                horizons,
                device,
                context_len=context_len,
                probe_epochs=int(tr_cfg.get("probe_epochs", 12)),
                freeze_epochs=int(tr_cfg.get("freeze_epochs", 4)),
                finetune_epochs=int(tr_cfg.get("finetune_epochs", 15)),
                run_finetune=True,
                batch_size=int(tr_cfg.get("batch_size", 64)),
                max_steps_per_epoch=int(tr_cfg.get("max_steps_per_epoch", 200)),
                backbone_lr=float(tr_cfg.get("backbone_lr", 2e-4)),
                head_lr=float(tr_cfg.get("head_lr", 1e-3)),
                patience=int(tr_cfg.get("patience", 4)),
                seed=seed,
                quick=quick,
            )
            results[pair_key][m] = tb
            del adapter
            if device.type == "cuda":
                torch.cuda.empty_cache()
    return results


def run_multistep_rollout(
    cfg: Dict[str, Any],
    device: torch.device,
    *,
    ckpt_dir: Optional[Path],
    seed: int,
    quick: bool,
) -> Dict[str, Any]:
    """TS-JEPA Fig. 3 style autoregressive rollout cumulative MSE at K in {1, 2, 4, 8, 16} (step=24)."""
    datasets = ["synthetic"] if quick else ["synthetic", "weather", "ETTh1"]
    models = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "shufflemtm"]
    step_h = 24
    max_k = 4 if quick else 16
    eval_ks = [1, 2, 4] if quick else [1, 2, 4, 8, 16]
    total_h = step_h * max_k
    context_len = int(cfg.get("context_len", 336))
    bs = 8 if quick else 32
    results: Dict[str, Any] = {}

    for ds in datasets:
        results[ds] = {}
        tr_ds = build_dataset(ds, "train", context_len=context_len, horizon=step_h, stride=1, seed=seed, max_windows=64 if quick else 4096)
        va_ds = build_dataset(ds, "val", context_len=context_len, horizon=step_h, stride=1, seed=seed, max_windows=24 if quick else 512)
        te_ds = build_dataset(ds, "test", context_len=context_len, horizon=total_h, stride=8, seed=seed, max_windows=16 if quick else 128)
        num_channels = tr_ds[0][0].size(-1)

        for m in models:
            adapter = _load_or_pretrain_ltsf(m, ds, num_channels, cfg, device, ckpt_dir=ckpt_dir, seed=seed, quick=quick)
            adapter.to(device).eval()
            with torch.no_grad():
                sample_feat, _ = adapter.encode_for_forecast(tr_ds[0][0].unsqueeze(0).to(device))
                feat_width = int(sample_feat.size(-1))

            # Fit 1-step (H=24) frozen readout head
            tr_cache = _extract_frozen_cache(adapter, tr_ds, device, bs)
            va_cache = _extract_frozen_cache(adapter, va_ds, device, bs)
            torch.manual_seed(seed)
            head = FlattenForecastHead(feat_width, step_h, dropout=0.1).to(device)
            opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
            tr_loader = DataLoader(
                torch.utils.data.TensorDataset(tr_cache[0], tr_cache[1], tr_cache[2], tr_cache[3][:, :step_h, :]),
                batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(seed),
            )
            va_loader = DataLoader(
                torch.utils.data.TensorDataset(va_cache[0], va_cache[1], va_cache[2], va_cache[3][:, :step_h, :]),
                batch_size=bs, shuffle=False,
            )
            best_val, best_state = float("inf"), copy.deepcopy(head.state_dict())
            for _ in range(2 if quick else 12):
                head.train()
                for f, mu, sd, y in tr_loader:
                    f = f.to(device, dtype=torch.float32)
                    mu = mu.to(device, dtype=torch.float32)
                    sd = sd.to(device, dtype=torch.float32)
                    y = y.to(device, dtype=torch.float32)
                    opt.zero_grad(set_to_none=True)
                    F.mse_loss(head(f, (mu, sd)), y).backward()
                    opt.step()
                head.eval()
                v_sq, v_cnt = 0.0, 0
                with torch.no_grad():
                    for f, mu, sd, y in va_loader:
                        f = f.to(device, dtype=torch.float32)
                        mu = mu.to(device, dtype=torch.float32)
                        sd = sd.to(device, dtype=torch.float32)
                        y = y.to(device, dtype=torch.float32)
                        err = head(f, (mu, sd)) - y
                        v_sq += float(err.square().sum().item())
                        v_cnt += int(err.numel())
                if v_sq / max(1, v_cnt) < best_val:
                    best_val = v_sq / max(1, v_cnt)
                    best_state = copy.deepcopy(head.state_dict())
            head.load_state_dict(best_state)
            head.eval()

            # Autoregressive rollout K steps
            step_sq = np.zeros(max_k, dtype=np.float64)
            step_cnt = np.zeros(max_k, dtype=np.float64)
            with torch.no_grad():
                for batch in DataLoader(te_ds, batch_size=bs, shuffle=False):
                    x_cur, y_full = _unpack_batch(batch)
                    x_cur = x_cur.to(device, dtype=torch.float32)
                    y_full = y_full.to(device, dtype=torch.float32)
                    for k in range(max_k):
                        feat, stats = adapter.encode_for_forecast(x_cur)
                        y_hat = head(feat.float(), tuple(s.float() for s in stats))  # [B, step_h, C]
                        y_gt = y_full[:, k * step_h : (k + 1) * step_h, :]
                        err = (y_hat - y_gt).square()
                        step_sq[k] += float(err.sum().item())
                        step_cnt[k] += int(err.numel())
                        x_cur = torch.cat([x_cur[:, step_h:, :], y_hat], dim=1)

            per_step_mse = step_sq / np.maximum(step_cnt, 1.0)
            cum_mse = np.cumsum(per_step_mse)
            results[ds][m] = {f"K={k}": float(cum_mse[k - 1]) for k in eval_ks}
            del adapter, head
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Supervised Vanilla DLinear 1-step AR rollout reference
        torch.manual_seed(seed)
        dlin = DLinear(context_len, step_h, num_channels, use_revin=False).to(device)
        opt = torch.optim.AdamW(dlin.parameters(), lr=5e-3, weight_decay=1e-2)
        tr_l = DataLoader(tr_ds, batch_size=bs, shuffle=True, generator=torch.Generator().manual_seed(seed))
        for _ in range(2 if quick else 15):
            dlin.train()
            for batch in tr_l:
                x, y = _unpack_batch(batch)
                opt.zero_grad(set_to_none=True)
                F.mse_loss(dlin(x.to(device, dtype=torch.float32)), y[:, :step_h, :].to(device, dtype=torch.float32)).backward()
                opt.step()
        dlin.eval()
        step_sq = np.zeros(max_k, dtype=np.float64)
        step_cnt = np.zeros(max_k, dtype=np.float64)
        with torch.no_grad():
            for batch in DataLoader(te_ds, batch_size=bs, shuffle=False):
                x_cur, y_full = _unpack_batch(batch)
                x_cur = x_cur.to(device, dtype=torch.float32)
                y_full = y_full.to(device, dtype=torch.float32)
                for k in range(max_k):
                    y_hat = dlin(x_cur)
                    y_gt = y_full[:, k * step_h : (k + 1) * step_h, :]
                    err = (y_hat - y_gt).square()
                    step_sq[k] += float(err.sum().item())
                    step_cnt[k] += int(err.numel())
                    x_cur = torch.cat([x_cur[:, step_h:, :], y_hat], dim=1)
        cum_mse = np.cumsum(step_sq / np.maximum(step_cnt, 1.0))
        results[ds]["dlinear"] = {f"K={k}": float(cum_mse[k - 1]) for k in eval_ks}
    return results


def build_pareto_summary(
    ltsf_json: Optional[Path],
    cls_json: Optional[Path],
    ad_json: Optional[Path],
) -> Dict[str, Any]:
    """Compute 4-Dimensional Pareto Frontier (LTSF x UEA x Native MTSAD x World-Model Moat)."""
    if not (ltsf_json and ltsf_json.exists() and cls_json and cls_json.exists() and ad_json and ad_json.exists()):
        return {}
    ltsf = json.loads(ltsf_json.read_text(encoding="utf-8"))
    cls = json.loads(cls_json.read_text(encoding="utf-8"))["runs"]
    ad = json.loads(ad_json.read_text(encoding="utf-8"))["runs"]

    candidate_models = sorted(
        set(m for ds in ltsf.values() if isinstance(ds, dict) for m in ds if m not in ("dlinear", "revin_dlinear"))
        & set(v["model"] for v in cls.values())
        & set(v["model"] for v in ad.values())
    )
    table: Dict[str, Dict[str, float]] = {}
    for m in candidate_models:
        # 1. LTSF mean FT MSE across all datasets & horizons
        ltsf_mses = []
        moat_r2s = []
        for ds, dval in ltsf.items():
            mv = dval.get(m, {})
            ft = mv.get("track_b", {}).get("finetune", {}) or mv.get("track_b", {}).get("linear_probe", {})
            for hv in ft.values():
                if isinstance(hv, dict) and "mse" in hv:
                    ltsf_mses.append(hv["mse"])
            for bkey in ("blackout_30pct", "blackout_50pct"):
                r2 = mv.get("track_c", {}).get(bkey, {}).get("r2")
                if isinstance(r2, (int, float)) and np.isfinite(r2):
                    moat_r2s.append(r2)
        uea_lp = [v["linear_probe"]["accuracy"] for v in cls.values() if v["model"] == m]
        ad_nat = [v["metrics"].get("native_auroc", v["metrics"]["point_auroc"]) for v in ad.values() if v["model"] == m]
        table[m] = {
            "ltsf_avg_mse": float(np.mean(ltsf_mses)) if ltsf_mses else float("nan"),
            "uea_lp_acc": float(np.mean(uea_lp)) if uea_lp else float("nan"),
            "mtsad_native_auroc": float(np.mean(ad_nat)) if ad_nat else float("nan"),
            "moat_blackout_r2": float(np.mean(moat_r2s)) if moat_r2s else float("nan"),
        }
    return table


def _render_markdown(payload: Dict[str, Any]) -> str:
    lines = ["# P1 Top-Venue SSL Highlights & 4-D Pareto Frontier Report (Protocol v8)", ""]
    if "low_label_ltsf" in payload:
        lines += ["## 1A. Low-Label Forecasting Efficiency (Frozen LP Avg MSE ↓)", ""]
        for ds, m_dict in payload["low_label_ltsf"].items():
            fracs = list(next(iter(m_dict.values())).keys()) if m_dict else []
            lines.append(f"### {ds}")
            lines.append("| Model | " + " | ".join(fracs) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(fracs)) + "|")
            for m, f_dict in m_dict.items():
                row = [m]
                for fr in fracs:
                    hs = f_dict.get(fr, {})
                    avg = np.mean([v["mse"] for v in hs.values()]) if hs else float("nan")
                    row.append(f"{avg:.4f}")
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    if "low_label_uea" in payload:
        lines += ["## 1B. Low-Label UEA Classification Efficiency (Frozen LP Accuracy ↑)", ""]
        for ds, m_dict in payload["low_label_uea"].items():
            fracs = list(next(iter(m_dict.values())).keys()) if m_dict else []
            lines.append(f"### {ds}")
            lines.append("| Model | " + " | ".join(fracs) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(fracs)) + "|")
            for m, f_dict in m_dict.items():
                row = [m] + [f"{f_dict[fr]['accuracy']*100:.2f}%" for fr in fracs]
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    if "cross_domain" in payload:
        lines += ["## 2. Cross-Domain & Cross-Channel-Count Transfer (LP / FT Avg MSE ↓)", ""]
        models = list(next(iter(payload["cross_domain"].values())).keys()) if payload["cross_domain"] else []
        lines.append("| Transfer Pair | " + " | ".join(models) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(models)) + "|")
        for pair, m_dict in payload["cross_domain"].items():
            row = [pair.replace("_to_", " -> ")]
            for m in models:
                lp = m_dict[m].get("linear_probe", {})
                ft = m_dict[m].get("finetune", {})
                lp_m = np.mean([v["mse"] for v in lp.values()]) if lp else float("nan")
                ft_m = np.mean([v["mse"] for v in ft.values()]) if ft else float("nan")
                row.append(f"{lp_m:.4f} / {ft_m:.4f}")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    if "rollout" in payload:
        lines += ["## 3. Multi-Step Autoregressive Rollout Stability (Cumulative MSE ↓, step=24)", ""]
        for ds, m_dict in payload["rollout"].items():
            ks = list(next(iter(m_dict.values())).keys()) if m_dict else []
            lines.append(f"### {ds}")
            lines.append("| Model | " + " | ".join(ks) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(ks)) + "|")
            for m, k_dict in m_dict.items():
                row = [m] + [f"{k_dict[k]:.4f}" for k in ks]
                lines.append("| " + " | ".join(row) + " |")
            lines.append("")

    if payload.get("pareto_4d"):
        lines += [
            "## 4. 4-Dimensional Pareto Frontier Summary (Single Unified Model)",
            "",
            "| Model | LTSF FT MSE ↓ | UEA LP Acc ↑ | MTSAD Native AUROC ↑ | World-Model Blackout $R^2$ ↑ |",
            "|---|---:|---:|---:|---:|",
        ]
        for m, v in payload["pareto_4d"].items():
            lines.append(
                f"| {m} | {v['ltsf_avg_mse']:.4f} | {v['uea_lp_acc']*100:.2f}% | "
                f"{v['mtsad_native_auroc']:.4f} | {v['moat_blackout_r2']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> Dict[str, Any]:
    parser = argparse.ArgumentParser(description="Run P1 SSL Highlights (Low-Label, Cross-Domain, Rollout, 4D Pareto).")
    parser.add_argument("--sota-config", type=Path, default=_PROJECT_ROOT / "benchmarking" / "configs" / "sota_v8.yaml")
    parser.add_argument("--cls-config", type=Path, default=_PROJECT_ROOT / "benchmarking" / "configs" / "classification_v8.yaml")
    parser.add_argument("--ltsf-ckpt-dir", type=Path, default=None)
    parser.add_argument("--cls-ckpt-dir", type=Path, default=None)
    parser.add_argument("--ltsf-results", type=Path, default=None)
    parser.add_argument("--cls-results", type=Path, default=None)
    parser.add_argument("--ad-results", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=_PROJECT_ROOT / "benchmarking" / "results_v8_highlights")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args(argv)

    sota_cfg = yaml.safe_load(args.sota_config.read_text(encoding="utf-8"))
    cls_cfg = yaml.safe_load(args.cls_config.read_text(encoding="utf-8"))
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    payload: Dict[str, Any] = {"seed": args.seed, "quick": args.quick}
    print("[P1 Highlights] 1A/4 Low-Label LTSF...", flush=True)
    payload["low_label_ltsf"] = run_low_label_ltsf(sota_cfg, device, ckpt_dir=args.ltsf_ckpt_dir, seed=args.seed, quick=args.quick)
    print("[P1 Highlights] 1B/4 Low-Label UEA...", flush=True)
    payload["low_label_uea"] = run_low_label_uea(cls_cfg, device, cls_ckpt_dir=args.cls_ckpt_dir, seed=args.seed, quick=args.quick)
    print("[P1 Highlights] 2/4 Cross-Domain Transfer...", flush=True)
    payload["cross_domain"] = run_cross_domain_transfer(sota_cfg, device, ckpt_dir=args.ltsf_ckpt_dir, seed=args.seed, quick=args.quick)
    print("[P1 Highlights] 3/4 Multi-Step Rollout Stability...", flush=True)
    payload["rollout"] = run_multistep_rollout(sota_cfg, device, ckpt_dir=args.ltsf_ckpt_dir, seed=args.seed, quick=args.quick)
    payload["pareto_4d"] = build_pareto_summary(args.ltsf_results, args.cls_results, args.ad_results)
    payload["elapsed_seconds"] = time.perf_counter() - t0

    (args.output_dir / "ssl_highlights.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "ssl_highlights_summary.md").write_text(_render_markdown(payload) + "\n", encoding="utf-8")
    print(f"[P1 Highlights] COMPLETE in {payload['elapsed_seconds']:.1f}s -> {args.output_dir}", flush=True)
    return payload


if __name__ == "__main__":
    main()
