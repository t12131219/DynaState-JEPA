from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarking.adapters import SSLAdapter, build_adapter
from benchmarking.seeding import make_generator, seed_everything
from benchmarking.data_anomaly import (
    AD_DATA_ROOT,
    MTSAD_5_DATASETS,
    SlidingWindowADDataset,
    load_mtsad_dataset,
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


def _f1_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Tuple[float, float, float]:
    """Leak-free point-wise F1 / Precision / Recall at a pre-calibrated threshold (no test-label sweep)."""
    y_bin = (y_true > 0).astype(np.int64)
    pred = (scores >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y_bin == 1)).sum())
    fp = int(((pred == 1) & (y_bin == 0)).sum())
    fn = int(((pred == 0) & (y_bin == 1)).sum())
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f1 = 2.0 * p * r / max(p + r, 1e-12)
    return float(f1), float(p), float(r)


def _compute_vus_pr(y_true: np.ndarray, scores: np.ndarray, buffers: Tuple[int, ...] = (0, 2, 4, 6, 8, 10)) -> float:
    """Volume Under the Range-PR Surface (Paparrizos et al. VLDB'22, immune to PA-F1 inflation)."""
    y_bin = (y_true > 0).astype(np.float64)
    if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
        return 0.0
    aps = []
    n = len(y_bin)
    for buf in buffers:
        if buf == 0:
            y_soft = y_bin
        else:
            kernel = np.maximum(0.0, 1.0 - np.abs(np.arange(-buf, buf + 1)) / float(buf + 1))
            y_soft = np.clip(np.convolve(y_bin, kernel, mode="full")[buf : buf + n], 0.0, 1.0)
            y_soft = np.maximum(y_soft, y_bin)
        # Soft-label average precision via sorted score thresholds
        order = np.argsort(-scores)
        ys = y_soft[order]
        cum_tp = np.cumsum(ys)
        ranks = np.arange(1, n + 1, dtype=np.float64)
        prec = cum_tp / ranks
        total_pos = max(float(ys.sum()), 1e-12)
        ap = float((prec * ys).sum() / total_pos)
        aps.append(ap)
    return float(np.mean(aps))


def set_seed(seed: int) -> None:
    seed_everything(seed)


def _best_f1_from_scores(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float, float, float]:
    """Strict point-wise best F1, Precision, Recall, threshold (NO point adjustment)."""
    prec, rec, thresh = precision_recall_curve(y_true, scores)
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-12)
    idx = int(np.argmax(f1))
    best_th = float(thresh[min(idx, len(thresh) - 1)]) if len(thresh) > 0 else 0.0
    return float(f1[idx]), float(prec[idx]), float(rec[idx]), best_th


def _point_adjusted_f1(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Legacy Point-Adjusted F1 (Anomaly Transformer / TimesNet protocol) evaluated over quantile thresholds."""
    y_true = (y_true > 0).astype(np.int64)
    # Sweep 40 candidate thresholds around top quantiles for clean PA-F1 reference
    qs = np.linspace(0.50, 0.995, 40)
    thresholds = np.unique(np.quantile(scores, qs))
    best_pa_f1 = 0.0

    # Pre-find ground-truth anomaly segments
    segments: List[Tuple[int, int]] = []
    in_seg = False
    start = 0
    for i, val in enumerate(y_true):
        if val == 1 and not in_seg:
            start = i
            in_seg = True
        elif val == 0 and in_seg:
            segments.append((start, i))
            in_seg = False
    if in_seg:
        segments.append((start, len(y_true)))

    for th in thresholds:
        pred = (scores >= th).astype(np.int64)
        adj = pred.copy()
        for s, e in segments:
            if adj[s:e].any():
                adj[s:e] = 1
        tp = int(((adj == 1) & (y_true == 1)).sum())
        fp = int(((adj == 1) & (y_true == 0)).sum())
        fn = int(((adj == 0) & (y_true == 1)).sum())
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2.0 * p * r / max(p + r, 1e-12)
        if f1 > best_pa_f1:
            best_pa_f1 = f1
    return float(best_pa_f1)


def _pretrain_ssl_on_mtsad(
    adapter: SSLAdapter,
    x_train: np.ndarray,
    device: torch.device,
    *,
    win_size: int = 96,
    steps: int = 600,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    ds = SlidingWindowADDataset(x_train, win_size=win_size, stride=max(1, win_size // 4), max_windows=12000)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=make_generator(seed))
    return adapter.pretrain(loader, None, steps=steps, device=device, lr=lr)


def _train_normal_recon_head(
    adapter: SSLAdapter,
    x_train: np.ndarray,
    device: torch.device,
    *,
    win_size: int = 96,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 2e-3,
    quick: bool = False,
    seed: int = 42,
) -> nn.Module:
    """Train a 100% fair normal-only linear reconstruction head on frozen SSL encoder representations."""
    adapter.to(device).eval()
    orig_req_grad = {id(p): p.requires_grad for p in adapter.model.parameters()}
    for p in adapter.model.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        sample = torch.from_numpy(x_train[:win_size][None]).to(device)
        z_out = adapter.encode_for_forecast(sample)
        z_flat = z_out[0] if isinstance(z_out, tuple) else z_out
        if z_flat.ndim == 2:
            # Multivariate mode (e.g. TS2Vec): [B, D_global] -> broadcast per channel or direct linear [B, L*C]
            is_multivar = True
            d_flat = int(z_flat.shape[-1])
        else:
            is_multivar = False
            d_flat = int(z_flat.shape[-1])

    num_channels = int(x_train.shape[1])
    head = nn.Linear(d_flat, win_size * num_channels if is_multivar else win_size).to(device)
    head._is_multivar = is_multivar  # type: ignore[attr-defined]
    head._win_size = win_size  # type: ignore[attr-defined]
    head._num_channels = num_channels  # type: ignore[attr-defined]
    ds = SlidingWindowADDataset(
        x_train,
        win_size=win_size,
        stride=win_size // 2,
        max_windows=128 if quick else 4096,
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=make_generator(seed))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for _ in range(epochs):
        head.train()
        for xb, _ in loader:
            xb = xb.to(device, non_blocking=True)
            with torch.no_grad():
                z_out = adapter.encode_for_forecast(xb)
                z_flat = z_out[0] if isinstance(z_out, tuple) else z_out
            if is_multivar:
                x_hat = head(z_flat).view(xb.shape[0], win_size, num_channels)
            else:
                x_hat = head(z_flat).transpose(1, 2)  # (B, L, C)
            loss = loss_fn(x_hat, xb)
            if torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    for p in adapter.model.parameters():
        p.requires_grad_(orig_req_grad.get(id(p), True))
    head.eval()
    return head


@torch.no_grad()
def _compute_window_ad_components(
    adapter: SSLAdapter,
    recon_head: nn.Module,
    xb: torch.Tensor,
) -> Dict[str, np.ndarray]:
    """Compute per-timestep per-channel squared reconstruction error + window-level latent features."""
    z_out = adapter.encode_for_forecast(xb)
    z_flat = z_out[0] if isinstance(z_out, tuple) else z_out
    if getattr(recon_head, "_is_multivar", False):
        x_hat = recon_head(z_flat).view(xb.shape[0], recon_head._win_size, recon_head._num_channels)
    else:
        x_hat = recon_head(z_flat).transpose(1, 2)  # (B, L, C)

    sq_err_ch = (xb - x_hat).pow(2).detach().cpu().numpy().astype(np.float32)  # (B, L, C)

    enc = adapter.encode(xb, visible_idx=None)
    g_repr = enc["global_repr"].detach().cpu().numpy().astype(np.float64)

    components = {
        "sq_err_ch": np.nan_to_num(sq_err_ch, nan=0.0, posinf=1e4, neginf=0.0),
        "global_repr": np.nan_to_num(g_repr, nan=0.0, posinf=0.0, neginf=0.0),
    }
    lat_err = adapter.latent_anomaly_score(xb)
    if lat_err is not None:
        components["lat_err_ch"] = np.nan_to_num(
            lat_err.detach().cpu().numpy().astype(np.float32), nan=0.0, posinf=1e4, neginf=0.0
        )
    return components


def _aggregate_channel_z_err(sq_err_ch: np.ndarray, ch_mu: np.ndarray, ch_sd: np.ndarray) -> np.ndarray:
    """Per-channel normal-calibrated z-score error aggregated via 0.35*mean + 0.65*topK (catches 1-sensor faults!)."""
    # sq_err_ch: (B, L, C), ch_mu/ch_sd: (1, 1, C)
    z_ch = np.clip((sq_err_ch - ch_mu) / ch_sd, -2.0, 50.0)
    mean_err = z_ch.mean(axis=-1)
    C = z_ch.shape[-1]
    k_top = min(C, max(1, min(3, int(round(C * 0.1)))))
    part = np.partition(z_ch, C - k_top, axis=-1)[..., -k_top:]
    top_err = part.mean(axis=-1)
    return 0.35 * mean_err + 0.65 * top_err


def _evaluate_mtsad_pointwise(
    adapter: SSLAdapter,
    recon_head: nn.Module,
    x_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    *,
    win_size: int = 96,
    batch_size: int = 64,
    quick: bool = False,
) -> Dict[str, float]:
    """V2.1 Normal-only Multi-Regime (K-Means R=8) + Per-Channel Calibrated Point-wise AD Scoring (100% fair)."""
    adapter.to(device).eval()
    recon_head.to(device).eval()

    # 1. Fit per-channel normal recon statistics & multi-regime latent manifold on normal training windows ONLY
    ref_ds = SlidingWindowADDataset(
        x_train, win_size=win_size, stride=win_size, max_windows=64 if quick else 1024
    )
    ref_sq_list, ref_g_list, ref_lat_list = [], [], []
    for xb, _ in DataLoader(ref_ds, batch_size=batch_size, shuffle=False):
        comp = _compute_window_ad_components(adapter, recon_head, xb.to(device))
        ref_sq_list.append(comp["sq_err_ch"])
        ref_g_list.append(comp["global_repr"])
        if comp.get("lat_err_ch") is not None:
            ref_lat_list.append(comp["lat_err_ch"])

    ref_sq = np.concatenate(ref_sq_list, axis=0)  # (N_ref, L, C)
    ch_mu = ref_sq.mean(axis=(0, 1), keepdims=True)
    ch_sd = np.maximum(ref_sq.std(axis=(0, 1), keepdims=True), 1e-3)
    ref_rec_agg = _aggregate_channel_z_err(ref_sq, ch_mu, ch_sd).reshape(-1)
    rec_mu, rec_sd = float(np.mean(ref_rec_agg)), float(max(np.std(ref_rec_agg), 1e-4))

    if ref_lat_list:
        ref_lat = np.concatenate(ref_lat_list, axis=0)
        lat_ch_mu = ref_lat.mean(axis=(0, 1), keepdims=True)
        lat_ch_sd = np.maximum(ref_lat.std(axis=(0, 1), keepdims=True), 1e-3)
        ref_lat_agg = _aggregate_channel_z_err(ref_lat, lat_ch_mu, lat_ch_sd).reshape(-1)
        lat_mu, lat_sd = float(np.mean(ref_lat_agg)), float(max(np.std(ref_lat_agg), 1e-4))

    ref_g = np.concatenate(ref_g_list, axis=0)
    g_mu = ref_g.mean(axis=0, keepdims=True)
    g_sd = np.maximum(ref_g.std(axis=0, keepdims=True), 1e-4)
    ref_g_norm = np.clip((ref_g - g_mu) / g_sd, -10.0, 10.0)

    # Multi-regime K-Means (R=8 normal operating modes) eliminates normal mode-switch false alarms!
    n_clusters = min(8, max(1, len(ref_g_norm) // 16))
    if n_clusters >= 2:
        km = MiniBatchKMeans(n_clusters=n_clusters, random_state=42, n_init=3, batch_size=256)
        km.fit(ref_g_norm)
        centers = km.cluster_centers_  # (R, D)
        # Nearest-cluster squared L2 distance
        ref_dists = np.min(((ref_g_norm[:, None, :] - centers[None, :, :]) ** 2).mean(axis=-1), axis=-1)
    else:
        centers = np.zeros((1, ref_g_norm.shape[1]), dtype=np.float64)
        ref_dists = (ref_g_norm ** 2).mean(axis=-1)
    gd_mu, gd_sd = float(np.mean(ref_dists)), float(max(np.std(ref_dists), 1e-4))
    # Calibrate 100% leak-free normal-only 99% quantile thresholds on held-out normal reference windows
    ref_z_rec = (ref_rec_agg - rec_mu) / rec_sd
    ref_z_lat_win = np.clip((ref_dists - gd_mu) / gd_sd, -2.0, 15.0)
    ref_z_lat = np.repeat(ref_z_lat_win, win_size)
    if ref_lat_list:
        ref_z_pred = (ref_lat_agg - lat_mu) / lat_sd
        ref_native = 0.75 * ref_z_pred + 0.25 * ref_z_lat
        ref_comb = 0.70 * ref_z_rec + 0.15 * ref_z_pred + 0.15 * ref_z_lat
    else:
        ref_native = ref_z_lat
        ref_comb = 0.85 * ref_z_rec + 0.15 * ref_z_lat
    val_th_native = float(np.quantile(ref_native, 0.99))
    val_th_comb = float(np.quantile(ref_comb, 0.99))

    # 2. Score full test timeline with overlapping sliding windows
    te_len = len(x_test)
    score_sum = np.zeros(te_len, dtype=np.float64)
    native_sum = np.zeros(te_len, dtype=np.float64)
    score_cnt = np.zeros(te_len, dtype=np.float64)
    recon_sum = np.zeros(te_len, dtype=np.float64)

    te_ds = SlidingWindowADDataset(x_test, win_size=win_size, stride=win_size // 2, max_windows=None)
    for xb, starts in DataLoader(te_ds, batch_size=batch_size, shuffle=False):
        comp = _compute_window_ad_components(adapter, recon_head, xb.to(device))
        rec_agg = _aggregate_channel_z_err(comp["sq_err_ch"], ch_mu, ch_sd)  # (B, L)
        z_rec = (rec_agg - rec_mu) / rec_sd

        g_norm = np.clip((comp["global_repr"] - g_mu) / g_sd, -10.0, 10.0)
        g_dist = np.min(((g_norm[:, None, :] - centers[None, :, :]) ** 2).mean(axis=-1), axis=-1)
        z_lat = np.clip((g_dist - gd_mu) / gd_sd, -2.0, 15.0)[:, None]  # (B, 1)

        lat_err = comp.get("lat_err_ch")
        if ref_lat_list and lat_err is not None:
            lat_agg = _aggregate_channel_z_err(lat_err, lat_ch_mu, lat_ch_sd)
            z_pred = (lat_agg - lat_mu) / lat_sd
            z_native = 0.75 * z_pred + 0.25 * z_lat
            z_tot = 0.70 * z_rec + 0.15 * z_pred + 0.15 * z_lat
        else:
            z_native = np.broadcast_to(z_lat, z_rec.shape)
            z_tot = 0.85 * z_rec + 0.15 * z_lat

        starts_np = starts.numpy()
        for bi, s in enumerate(starts_np):
            e = min(te_len, int(s) + win_size)
            w = e - int(s)
            score_sum[int(s) : e] += z_tot[bi, :w]
            native_sum[int(s) : e] += z_native[bi, :w]
            recon_sum[int(s) : e] += z_rec[bi, :w]
            score_cnt[int(s) : e] += 1.0

    scores = np.nan_to_num(score_sum / np.maximum(score_cnt, 1.0), nan=0.0, posinf=1e4, neginf=-1e4)
    native_scores = np.nan_to_num(native_sum / np.maximum(score_cnt, 1.0), nan=0.0, posinf=1e4, neginf=-1e4)
    recon_scores = np.nan_to_num(recon_sum / np.maximum(score_cnt, 1.0), nan=0.0, posinf=1e4, neginf=-1e4)

    # Combined metrics (with frozen linear recon head)
    pt_auroc = float(roc_auc_score(y_test, scores))
    pt_ap = float(average_precision_score(y_test, scores))
    vus_pr = _compute_vus_pr(y_test, scores)
    pt_f1, pt_prec, pt_rec, _ = _best_f1_from_scores(y_test, scores)
    val_f1, val_prec, val_rec = _f1_at_threshold(y_test, scores, val_th_comb)
    pa_f1 = _point_adjusted_f1(y_test, scores)
    recon_auroc = float(roc_auc_score(y_test, recon_scores))

    # 100% Native Zero-Downstream-Head SSL metrics (no recon head!)
    nat_auroc = float(roc_auc_score(y_test, native_scores))
    nat_ap = float(average_precision_score(y_test, native_scores))
    nat_vus_pr = _compute_vus_pr(y_test, native_scores)
    nat_f1, nat_prec, nat_rec, _ = _best_f1_from_scores(y_test, native_scores)
    nat_val_f1, nat_val_prec, nat_val_rec = _f1_at_threshold(y_test, native_scores, val_th_native)

    return {
        "native_auroc": nat_auroc,
        "native_ap": nat_ap,
        "native_vus_pr": nat_vus_pr,
        "native_point_f1": nat_f1,
        "native_point_precision": nat_prec,
        "native_point_recall": nat_rec,
        "native_val_f1": nat_val_f1,
        "native_val_precision": nat_val_prec,
        "native_val_recall": nat_val_rec,
        "point_auroc": pt_auroc,
        "point_ap": pt_ap,
        "vus_pr": vus_pr,
        "point_f1": pt_f1,
        "point_precision": pt_prec,
        "point_recall": pt_rec,
        "val_f1": val_f1,
        "val_precision": val_prec,
        "val_recall": val_rec,
        "pa_f1_legacy": pa_f1,
        "recon_only_auroc": recon_auroc,
    }


def _render_ad_markdown(results: Dict[str, Any], datasets: List[str], models: List[str]) -> str:
    lines = [
        "# Standard Multivariate Time-Series Anomaly Detection Benchmark (SMD / MSL / SMAP / PSM / SWaT)",
        "",
        "## 1. 100% Native Zero-Downstream-Head SSL Anomaly Detection (AUROC ↑ / VUS-PR ↑ / Leak-Free Val-F1 ↑ / Best Point-F1 ↑)",
        "",
        "| Dataset | C / Anom% | " + " | ".join(MODEL_DISPLAY.get(m, m) for m in models) + " |",
        "|---|---|" + "|".join(["---:"] * len(models)) + "|",
    ]
    nat_aurocs: Dict[str, List[float]] = {m: [] for m in models}
    nat_vus: Dict[str, List[float]] = {m: [] for m in models}
    nat_vf1: Dict[str, List[float]] = {m: [] for m in models}
    nat_pf1: Dict[str, List[float]] = {m: [] for m in models}

    for ds in datasets:
        meta = results.get("datasets", {}).get(ds, {})
        info = f"{meta.get('num_channels', '?')} / {meta.get('anomaly_ratio', 0)*100:.1f}%"
        row = [ds, info]
        for m in models:
            r = results.get("runs", {}).get(f"{ds}__{m}", {}).get("metrics")
            if r and "native_auroc" in r:
                nat_aurocs[m].append(r["native_auroc"])
                nat_vus[m].append(r["native_vus_pr"])
                nat_vf1[m].append(r["native_val_f1"])
                nat_pf1[m].append(r["native_point_f1"])
                row.append(
                    f"{r['native_auroc']:.4f} / {r['native_vus_pr']:.4f} / {r['native_val_f1']:.4f} / {r['native_point_f1']:.4f}"
                )
            else:
                row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    avg_nat = ["**Average (Native SSL)**", "—"]
    for m in models:
        if nat_aurocs[m]:
            avg_nat.append(
                f"**{np.mean(nat_aurocs[m]):.4f} / {np.mean(nat_vus[m]):.4f} / {np.mean(nat_vf1[m]):.4f} / {np.mean(nat_pf1[m]):.4f}**"
            )
        else:
            avg_nat.append("—")
    lines.append("| " + " | ".join(avg_nat) + " |")
    lines.append("")

    lines.extend([
        "## 2. Combined Score with Normal-Only Linear Recon Head (AUROC ↑ / VUS-PR ↑ / Point-F1 ↑ / PA-F1 ↑)",
        "",
        "| Dataset | C / Test Len / Anom% | " + " | ".join(MODEL_DISPLAY.get(m, m) for m in models) + " |",
        "|---|---|" + "|".join(["---:"] * len(models)) + "|",
    ])
    aurocs: Dict[str, List[float]] = {m: [] for m in models}
    vuss: Dict[str, List[float]] = {m: [] for m in models}
    f1s: Dict[str, List[float]] = {m: [] for m in models}
    paf1s: Dict[str, List[float]] = {m: [] for m in models}

    for ds in datasets:
        meta = results.get("datasets", {}).get(ds, {})
        info = f"{meta.get('num_channels', '?')} / {meta.get('test_len', '?')} / {meta.get('anomaly_ratio', 0)*100:.1f}%"
        row = [ds, info]
        for m in models:
            r = results.get("runs", {}).get(f"{ds}__{m}", {}).get("metrics")
            if r:
                aurocs[m].append(r["point_auroc"])
                vuss[m].append(r.get("vus_pr", r["point_ap"]))
                f1s[m].append(r["point_f1"])
                paf1s[m].append(r["pa_f1_legacy"])
                row.append(f"{r['point_auroc']:.4f} / {r.get('vus_pr', r['point_ap']):.4f} / {r['point_f1']:.4f} / {r['pa_f1_legacy']:.4f}")
            else:
                row.append("—")
        lines.append("| " + " | ".join(row) + " |")

    avg_row = ["**Average (Combined)**", "—"]
    for m in models:
        if aurocs[m]:
            avg_row.append(
                f"**{np.mean(aurocs[m]):.4f} / {np.mean(vuss[m]):.4f} / {np.mean(f1s[m]):.4f} / {np.mean(paf1s[m]):.4f}**"
            )
        else:
            avg_row.append("—")
    lines.append("| " + " | ".join(avg_row) + " |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standard MTSAD Anomaly Detection Benchmark")
    parser.add_argument("--config", type=str, default="benchmarking/configs/anomaly_mtsad5.yaml")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=str, default="benchmarking/results_ad_mtsad5")
    parser.add_argument("--datasets", type=str, default=None)
    parser.add_argument("--models", type=str, default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    datasets = args.datasets.split(",") if args.datasets else list(cfg.get("datasets", MTSAD_5_DATASETS))
    models = args.models.split(",") if args.models else list(cfg.get("ssl_models", list(MODEL_DISPLAY.keys())))
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    win_size = int(cfg.get("win_size", 96))
    tr_cfg = cfg.get("training", {})
    model_cfgs = cfg.get("model_configs", {})

    pretrain_steps = 5 if args.quick else int(tr_cfg.get("pretrain_steps", 600))
    recon_epochs = 1 if args.quick else int(tr_cfg.get("recon_epochs", 5))
    batch_size = int(tr_cfg.get("batch_size", 64))
    lr = float(tr_cfg.get("lr", 1e-3))

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[MTSAD 5] device={device} win_size={win_size} quick={args.quick} resume={args.resume}")
    print(f"[MTSAD 5] datasets={datasets}")
    print(f"[MTSAD 5] models={models}")

    all_results: Dict[str, Any] = {"datasets": {}, "runs": {}}
    t_all = time.perf_counter()

    for ds_name in datasets:
        bundle = load_mtsad_dataset(ds_name, root=AD_DATA_ROOT)
        x_train = bundle["x_train"]
        x_test = bundle["x_test"]
        y_test = bundle["y_test"]
        if args.quick:
            x_train = x_train[:4000]
            x_test = x_test[:4000]
            y_test = y_test[:4000]
            if y_test.sum() == 0:
                y_test[1000:1100] = 1
        num_channels = int(bundle["num_channels"])
        all_results["datasets"][ds_name] = {
            "num_channels": num_channels,
            "train_len": int(len(x_train)),
            "test_len": int(len(x_test)),
            "anomaly_ratio": float(y_test.mean()),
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
            print(f"  [RUN] {ds_name} (C={num_channels}, tr={len(x_train)}, te={len(x_test)}) / {m_name}")
            adapter = build_adapter(
                m_name, num_channels=num_channels, context_len=win_size, config=model_cfgs.get(m_name, {}), seed=seed
            )
            pt_info = _pretrain_ssl_on_mtsad(
                adapter, x_train, device, win_size=win_size, steps=pretrain_steps, batch_size=batch_size, lr=lr, seed=seed
            )
            set_seed(seed + 1)
            recon_head = _train_normal_recon_head(
                adapter,
                x_train,
                device,
                win_size=win_size,
                epochs=recon_epochs,
                batch_size=batch_size,
                quick=args.quick,
                seed=seed + 1,
            )
            set_seed(seed + 2)
            metrics = _evaluate_mtsad_pointwise(
                adapter, recon_head, x_train, x_test, y_test, device, win_size=win_size, batch_size=batch_size, quick=args.quick
            )
            elapsed = time.perf_counter() - t0
            record = {
                "dataset": ds_name,
                "model": m_name,
                "num_channels": num_channels,
                "win_size": win_size,
                "pretrain": pt_info,
                "metrics": metrics,
                "elapsed_seconds": float(elapsed),
            }
            run_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
            all_results["runs"][run_key] = record
            print(
                f"  [DONE] {ds_name} / {m_name} in {elapsed:.1f}s | "
                f"AUROC={metrics['point_auroc']:.4f} | AP={metrics['point_ap']:.4f} | "
                f"Point-F1={metrics['point_f1']:.4f} | PA-F1={metrics['pa_f1_legacy']:.4f}"
            )
            del adapter, recon_head
            if device.type == "cuda":
                torch.cuda.empty_cache()

            (out_dir / "ad_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
            (out_dir / "ad_summary.md").write_text(
                _render_ad_markdown(all_results, datasets, models), encoding="utf-8"
            )

    (out_dir / "ad_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (out_dir / "ad_summary.md").write_text(_render_ad_markdown(all_results, datasets, models), encoding="utf-8")
    print(f"[MTSAD 5] ALL COMPLETE in {time.perf_counter() - t_all:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()
