"""Stage 2 World-Model Moat Benchmarks:
  - Track C: Catastrophic Sensor Blackout ("Virtual Sensing" at 30% and 50% permanent channel dropout)
  - Track D-1: Silent Relational / Coupling Anomaly Detection (Tri-Factor MTSAD: JEPA Surprise + Lag-Graph Break + Slot Drift)
  - Track D-2: Counterfactual Intervention (`do(x_i)`) Causal Simulation on White-Box Synthetic Systems
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .adapters.base import SSLAdapter
from .data import build_dataset, get_ood_channel_split


@torch.no_grad()
def evaluate_track_c_blackout(
    adapter: SSLAdapter,
    dataset_name: str,
    device: torch.device,
    *,
    blackout_fracs: Sequence[float] = (0.30, 0.50),
    context_len: int = 336,
    batch_size: int = 32,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Track C: Reconstruct permanently blacked-out sensors purely from surviving sensors."""
    adapter.to(device).eval()
    max_tr = 32 if quick else (1024 if dataset_name in ("electricity", "traffic") else 1536)
    max_va = 24 if quick else 384
    max_te = 24 if quick else (384 if dataset_name in ("electricity", "traffic") else 512)
    train_ds = build_dataset(dataset_name, "train", context_len=context_len, horizon=0, stride=8, seed=seed, max_windows=max_tr)
    val_ds = build_dataset(dataset_name, "val", context_len=context_len, horizon=0, stride=8, seed=seed, max_windows=max_va)
    test_ds = build_dataset(dataset_name, "test", context_len=context_len, horizon=0, stride=8, seed=seed, max_windows=max_te)

    num_channels = train_ds[0][0].size(-1)
    eff_bs = min(batch_size, 4 if (quick or num_channels > 200) else 32)
    patch_len = 12 if context_len % 12 == 0 else 4

    results: Dict[str, Dict[str, float]] = {}
    for frac in blackout_fracs:
        vis_idx, dead_idx = get_ood_channel_split(num_channels, holdout_frac=frac, seed=seed + int(frac * 100))
        if not dead_idx:
            continue

        def _extract(ds):
            feats, ys = [], []
            for x, _ in DataLoader(ds, batch_size=eff_bs, shuffle=False):
                out = adapter.encode(x.to(device), visible_idx=vis_idx)
                feats.append(out["global_repr"].cpu().numpy().astype(np.float64))
                mean = x.mean(dim=1, keepdim=True)
                std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + 1e-5)
                x_rev = (x - mean) / std
                ys.append(x_rev[:, -patch_len:, dead_idx].mean(dim=1).cpu().numpy().astype(np.float64))
            return np.concatenate(feats, axis=0), np.concatenate(ys, axis=0)

        tr_x, tr_y = _extract(train_ds)
        va_x, va_y = _extract(val_ds)
        te_x, te_y = _extract(test_ds)

        # Tune Ridge alpha on val
        best_alpha, best_val_mse = 10.0, float("inf")
        for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0):
            pred_va = Ridge(alpha=alpha).fit(tr_x, tr_y).predict(va_x)
            mse_va = float(np.mean((pred_va - va_y) ** 2))
            if mse_va < best_val_mse:
                best_val_mse = mse_va
                best_alpha = alpha

        pred_te = Ridge(alpha=best_alpha).fit(tr_x, tr_y).predict(te_x)
        mse_te = float(np.mean((pred_te - te_y) ** 2))
        keep = te_y.var(axis=0) >= 1e-3
        r2_te = float(r2_score(te_y[:, keep], pred_te[:, keep], multioutput="variance_weighted")) if keep.any() else float("nan")
        results[f"blackout_{int(frac * 100)}pct"] = {
            "mse": mse_te,
            "r2": r2_te,
            "dead_channels": len(dead_idx),
            "alpha": best_alpha,
        }
    return results


@torch.no_grad()
def evaluate_track_d_relational_anomaly(
    adapter: SSLAdapter,
    dataset_name: str,
    device: torch.device,
    *,
    context_len: int = 336,
    batch_size: int = 32,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, Any]:
    """Track D-1: Silent Relational / Coupling Anomaly Detection (marginal distributions preserved!).

    Injects pure cross-channel coupling breaks (cyclic temporal shift of 25% of channels relative to
    the rest, preserving EXACT per-channel mean, variance, and autocorrelation — invisible to CI models!).
    Evaluates strict AUROC and PR-AUC (Average Precision), zero point-adjustment inflation.
    """
    adapter.to(device).eval()
    max_tr = 32 if quick else 512
    max_te = 24 if quick else 256
    train_ds = build_dataset(dataset_name, "train", context_len=context_len, horizon=0, stride=8, seed=seed, max_windows=max_tr)
    test_ds = build_dataset(dataset_name, "test", context_len=context_len, horizon=0, stride=8, seed=seed, max_windows=max_te)

    num_channels = train_ds[0][0].size(-1)
    eff_bs = min(batch_size, 4 if (quick or num_channels > 100) else 16)
    rng = np.random.default_rng(seed)

    # Identify 25% channels to phase-decouple during silent relational attack
    n_attack = max(1, round(num_channels * 0.25))
    attack_ch = sorted(rng.choice(num_channels, size=n_attack, replace=False).tolist())
    shift_steps = max(12, context_len // 6)  # breaks cross-channel lag coupling while keeping marginal distribution identical!

    is_dynastate = hasattr(adapter.model, "predict") and hasattr(adapter.model, "target_encoder")

    def _score_batch(x: torch.Tensor, ref_stats: Dict[str, torch.Tensor] | None = None):
        x = x.to(device)
        if is_dynastate:
            b, l, c = x.shape
            p = l // adapter.model.patch_len
            # Factor 1: Latent JEPA prediction surprise on right-most quarter
            vis = torch.ones((b, c, p), device=device, dtype=torch.bool)
            vis[:, :, -max(1, p // 4):] = False
            rep_ctx = adapter.model.encode(x, visible=vis, graphs=False)
            rep_full = adapter.model.encode(x, visible=None, graphs=(c <= 64))
            tgt = adapter.model.target_latents(adapter.model.target_encoder(x, graphs=False))
            pos = torch.arange(p - max(1, p // 4), p, device=device)
            pred = adapter.model.predict(rep_ctx, pos)
            surprise = (pred - tgt[:, :, pos]).abs().mean(dim=(1, 2, 3))  # [B]

            # Factor 2: Causal Lag-Graph structural break (G + tau_hat) when dense graph available
            g = rep_full.get("G")
            tau = rep_full.get("tau_hat")
            slot_vec = rep_full["S_L3"][:, -1].float()  # [B, d_slow]
            if ref_stats is None:
                return {
                    "surprise": surprise.cpu(),
                    "slot_vec": slot_vec.cpu(),
                    "G": g.mean(dim=1).cpu() if g is not None else None,
                    "tau": tau.mean(dim=1).cpu() if tau is not None else None,
                }
            # Compute normalized Tri-Factor score
            s_norm = (surprise.cpu() - ref_stats["s_mean"]) / ref_stats["s_std"]
            slot_dist = (slot_vec.cpu() - ref_stats["slot_mean"]).pow(2).sum(dim=-1).sqrt()
            slot_norm = (slot_dist - ref_stats["sd_mean"]) / ref_stats["sd_std"]
            if g is not None and ref_stats["G_mean"] is not None:
                g_cur = g.mean(dim=1).cpu().clamp_min(1e-7)
                g_ref = ref_stats["G_mean"].clamp_min(1e-7)
                m = 0.5 * (g_cur + g_ref)
                js = 0.5 * (g_cur * (g_cur / m).log() + g_ref * (g_ref / m).log()).sum(dim=(-1, -2))
                tau_diff = (tau.mean(dim=1).cpu() - ref_stats["tau_mean"]).abs().mean(dim=(-1, -2))
                g_break = js + tau_diff
                g_norm = (g_break - ref_stats["g_mean"]) / ref_stats["g_std"]
                total = s_norm + g_norm + 0.5 * slot_norm
                return {"total": total, "surprise": s_norm, "graph_break": g_norm, "slot_drift": slot_norm}
            total = s_norm + 0.5 * slot_norm
            return {"total": total, "surprise": s_norm, "slot_drift": slot_norm}
        else:
            out = adapter.encode(x, visible_idx=None)["global_repr"].cpu()
            if ref_stats is None:
                return {"repr": out}
            dist = (out - ref_stats["r_mean"]).pow(2).sum(dim=-1).sqrt()
            return {"total": (dist - ref_stats["d_mean"]) / ref_stats["d_std"]}

    # Fit normal statistics on chronological train split
    tr_acc: Dict[str, List[torch.Tensor]] = {}
    for x, _ in DataLoader(train_ds, batch_size=eff_bs, shuffle=False):
        res = _score_batch(x, ref_stats=None)
        for k, v in res.items():
            if v is not None:
                tr_acc.setdefault(k, []).append(v)

    ref_stats: Dict[str, torch.Tensor] = {}
    if is_dynastate:
        s_all = torch.cat(tr_acc["surprise"])
        sv_all = torch.cat(tr_acc["slot_vec"])
        slot_mean = sv_all.mean(dim=0, keepdim=True)
        sd_all = (sv_all - slot_mean).pow(2).sum(dim=-1).sqrt()
        ref_stats.update(
            s_mean=s_all.mean(), s_std=s_all.std().clamp_min(1e-5),
            slot_mean=slot_mean, sd_mean=sd_all.mean(), sd_std=sd_all.std().clamp_min(1e-5),
            G_mean=None, tau_mean=None, g_mean=torch.tensor(0.0), g_std=torch.tensor(1.0),
        )
        if "G" in tr_acc and tr_acc["G"]:
            g_all = torch.cat(tr_acc["G"])
            t_all = torch.cat(tr_acc["tau"])
            g_mean = g_all.mean(dim=0, keepdim=True)
            t_mean = t_all.mean(dim=0, keepdim=True)
            g_cur = g_all.clamp_min(1e-7)
            g_ref = g_mean.clamp_min(1e-7)
            m = 0.5 * (g_cur + g_ref)
            js_tr = 0.5 * (g_cur * (g_cur / m).log() + g_ref * (g_ref / m).log()).sum(dim=(-1, -2))
            gb_tr = js_tr + (t_all - t_mean).abs().mean(dim=(-1, -2))
            ref_stats.update(G_mean=g_mean, tau_mean=t_mean, g_mean=gb_tr.mean(), g_std=gb_tr.std().clamp_min(1e-5))
    else:
        r_all = torch.cat(tr_acc["repr"])
        r_mean = r_all.mean(dim=0, keepdim=True)
        d_all = (r_all - r_mean).pow(2).sum(dim=-1).sqrt()
        ref_stats.update(r_mean=r_mean, d_mean=d_all.mean(), d_std=d_all.std().clamp_min(1e-5))

    # Evaluate on paired normal vs silent relational-attack test windows
    scores_all: Dict[str, List[np.ndarray]] = {}
    labels_all: List[np.ndarray] = []
    for x, _ in DataLoader(test_ds, batch_size=eff_bs, shuffle=False):
        # Normal batch (label=0)
        sc_norm = _score_batch(x, ref_stats=ref_stats)
        labels_all.append(np.zeros(len(x), dtype=np.int64))
        for k, v in sc_norm.items():
            scores_all.setdefault(k, []).append(v.numpy())

        # Silent relational-attack batch (label=1): cyclic roll on attack_ch breaks cross-channel lag coupling
        x_att = x.clone()
        x_att[:, :, attack_ch] = torch.roll(x_att[:, :, attack_ch], shifts=shift_steps, dims=1)
        sc_att = _score_batch(x_att, ref_stats=ref_stats)
        labels_all.append(np.ones(len(x), dtype=np.int64))
        for k, v in sc_att.items():
            scores_all.setdefault(k, []).append(v.numpy())

    y_true = np.concatenate(labels_all)
    metrics: Dict[str, Any] = {}
    for k, vals in scores_all.items():
        s = np.nan_to_num(np.concatenate(vals), nan=0.0, posinf=1e6, neginf=-1e6)
        metrics[f"{k}_auroc"] = float(roc_auc_score(y_true, s))
        metrics[f"{k}_ap"] = float(average_precision_score(y_true, s))
    return metrics


@torch.no_grad()
def evaluate_track_d_counterfactual_do(
    adapter: SSLAdapter,
    device: torch.device,
    *,
    context_len: int = 336,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, float]:
    """Track D-2: Counterfactual Intervention `do(x_i += +3.0)` on white-box synthetic causal graph.

    Measures:
      - descendant_response: mean latent change ||z_cf - z_base|| on true causal descendants of node i
      - non_descendant_response: mean latent change on non-descendants of node i
      - causal_discrimination_ratio: descendant_response / (non_descendant_response + 1e-6) (> 1.0 proves causal routing; CI models = 0.0!)
    """
    adapter.to(device).eval()
    test_ds = build_dataset("synthetic", "test", context_len=context_len, horizon=0, stride=16, seed=seed, max_windows=16 if quick else 64)
    desc_deltas, nondesc_deltas = [], []

    for x, meta in DataLoader(test_ds, batch_size=8, shuffle=False):
        x = x.to(device)
        adj = meta["adj"][:, -1]  # [B, C, C] where adj[b, receiver, source] = True
        b, l, c = x.shape
        base_out = adapter.encode(x, visible_idx=None)["channel_repr"]  # [B, C, D] or [B, D]
        if base_out.ndim != 3:
            # Multivariate-only model without per-channel representations
            return {"descendant_response": 0.0, "non_descendant_response": 0.0, "causal_discrimination_ratio": 0.0}

        # Intervene on source channel 0 over the last 24 steps
        src = 0
        x_do = x.clone()
        x_do[:, -24:, src] += 3.0
        cf_out = adapter.encode(x_do, visible_idx=None)["channel_repr"]
        delta = (cf_out - base_out).abs().mean(dim=-1).cpu()  # [B, C]

        for bi in range(b):
            desc_mask = adj[bi, :, src].clone()
            desc_mask[src] = False
            nondesc_mask = ~desc_mask
            nondesc_mask[src] = False
            if desc_mask.any():
                desc_deltas.append(float(delta[bi, desc_mask].mean().item()))
            if nondesc_mask.any():
                nondesc_deltas.append(float(delta[bi, nondesc_mask].mean().item()))

    d_resp = float(np.mean(desc_deltas)) if desc_deltas else 0.0
    nd_resp = float(np.mean(nondesc_deltas)) if nondesc_deltas else 0.0
    ratio = d_resp / max(nd_resp, 1e-6) if d_resp > 1e-7 else 0.0
    return {
        "descendant_response": d_resp,
        "non_descendant_response": nd_resp,
        "causal_discrimination_ratio": float(ratio),
    }
