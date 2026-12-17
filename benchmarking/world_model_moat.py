"""Stage 2 World-Model Moat & Tri-Task Benchmarks (v2.0 STAR Upgraded):
  - Track C: Catastrophic Sensor Blackout ("Virtual Sensing" at 30% & 50% permanent drop)
  - Track D-1: STAR Regime-Conditioned Quad-Factor Silent Relational Anomaly Detection (Strict AUROC / PR-AUC)
  - Track D-2: Counterfactual Intervention (`do(x_0 += +3.0)`) Causal Simulation on White-Box Synthetic
  - Track E: Real-World Multivariate Classification (from weather/electricity/traffic timestamps + synthetic)
  - Track F: Composite Standard MTSAD (Point Spike + Contextual Drift + Frequency/Shape Distortion)
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .adapters.base import SSLAdapter
from .data import DATA_ROOT, DATASET_REGISTRY, build_dataset, get_ood_channel_split, ltsf_split_bounds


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
def _compute_star_quad_raw_features(adapter: SSLAdapter, x: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    """Extract raw per-window anomaly signals for STAR Quad-Factor scoring (works for v2, v1.x, and baselines)."""
    x = x.to(device)
    b, l, c = x.shape
    is_v2 = hasattr(adapter.model, "mtm_decoder") and hasattr(adapter.model, "lag_graph")
    is_v1 = (not is_v2) and hasattr(adapter.model, "predict") and hasattr(adapter.model, "target_encoder")

    if is_v2:
        p = adapter.model.num_patches
        # 1. Cross-Channel 4-block Counterfactual JEPA Surprise (catches relational breaks!)
        tgt = adapter.model._target_latents(x)
        xch_err = x.new_zeros(b)
        n_blocks = min(4, c)
        for blk_idx in range(n_blocks):
            vis = torch.ones((b, c, p), device=device, dtype=torch.bool)
            vis[:, blk_idx::n_blocks, :] = False
            rep_b = adapter.model.encode(x, visible=vis, tau_s=0.5, graphs=False, loo_mask=True)
            pred_b = adapter.model.predict(rep_b, torch.arange(p, device=device))
            m_b = ~vis
            # Top-25% patch surprise aggregation
            per_patch = (pred_b - tgt).abs().mean(dim=-1)  # [B, C, P]
            masked_vals = per_patch.masked_fill(~m_b, 0.0).sum(dim=1) / m_b.float().sum(dim=1).clamp_min(1.0)
            k_top = max(1, p // 4)
            xch_err = xch_err + masked_vals.topk(k_top, dim=-1).values.mean(dim=-1) / n_blocks

        # 2. Dual-Domain Time + Frequency Reconstruction Error (catches point/shape/frequency anomalies!)
        raw, _ = adapter.model.revin(x)
        raw_p = raw[:, : p * adapter.model.patch_len, :].transpose(1, 2).reshape(b, c, p, adapter.model.patch_len)
        vis_half = torch.ones((b, c, p), device=device, dtype=torch.bool)
        vis_half[:, :, 1::2] = False
        h_half = adapter.model._encode_spec(raw, vis_half, target=False)
        rec = adapter.model.mtm_decoder(h_half.flatten(0, 1), h_half.flatten(0, 1)).reshape(b, c, p, adapter.model.patch_len)
        time_err = (rec[:, :, 1::2] - raw_p[:, :, 1::2]).square().mean(dim=(1, 3))  # [B, P/2]
        freq_rec = torch.fft.rfft(rec[:, :, 1::2].float(), dim=-1).abs()
        freq_raw = torch.fft.rfft(raw_p[:, :, 1::2].float(), dim=-1).abs()
        freq_err = (freq_rec - freq_raw).square().mean(dim=(1, 3))
        tf_err = (time_err + freq_err).topk(max(1, time_err.size(1) // 4), dim=-1).values.mean(dim=-1)

        # 3. Full-resolution Complex Coherence + Causal Lag Graph + Regime State
        rep_full = adapter.model.encode(x, visible=None, tau_s=0.5, graphs=(c <= 64), loo_mask=False)
        g = rep_full["G"].mean(dim=1).cpu() if rep_full["G"] is not None else None
        coh = rep_full["coh_matrix"].cpu() if rep_full["coh_matrix"] is not None else None
        tau = rep_full["tau_hat"].mean(dim=1).cpu()
        state = rep_full["S_L3_slots"][:, -1].float().flatten(-2).cpu()
        return {"xch": xch_err.cpu(), "tf": tf_err.cpu(), "G": g, "coh": coh, "tau": tau, "state": state}

    if is_v1:
        p = l // adapter.model.patch_len
        tgt = adapter.model.target_latents(adapter.model.target_encoder(x, graphs=False))
        # Cross-channel 4-block surprise
        xch_err = x.new_zeros(b)
        n_blocks = min(4, c)
        for blk_idx in range(n_blocks):
            vis = torch.ones((b, c, p), device=device, dtype=torch.bool)
            vis[:, blk_idx::n_blocks, :] = False
            rep_b = adapter.model.encode(x, visible=vis, graphs=False)
            pred_b = adapter.model.predict(rep_b, torch.arange(p, device=device))
            m_b = ~vis
            per_patch = (pred_b - tgt).abs().mean(dim=-1)
            masked_vals = per_patch.masked_fill(~m_b, 0.0).sum(dim=1) / m_b.float().sum(dim=1).clamp_min(1.0)
            xch_err = xch_err + masked_vals.topk(max(1, p // 4), dim=-1).values.mean(dim=-1) / n_blocks
        # Temporal suffix surprise
        vis_t = torch.ones((b, c, p), device=device, dtype=torch.bool)
        vis_t[:, :, -max(1, p // 4) :] = False
        rep_t = adapter.model.encode(x, visible=vis_t, graphs=False)
        pos = torch.arange(p - max(1, p // 4), p, device=device)
        tf_err = (adapter.model.predict(rep_t, pos) - tgt[:, :, pos]).abs().mean(dim=(1, 2, 3))
        rep_full = adapter.model.encode(x, visible=None, graphs=(c <= 64))
        g = rep_full["G"].mean(dim=1).cpu() if rep_full["G"] is not None else None
        tau = rep_full["tau_hat"].mean(dim=1).cpu()
        state = rep_full["S_L3"][:, -1].float().cpu()
        return {"xch": xch_err.cpu(), "tf": tf_err.cpu(), "G": g, "coh": None, "tau": tau, "state": state}

    # Baselines: representation Mahalanobis distance
    rep = adapter.encode(x, visible_idx=None)["global_repr"].cpu()
    return {"repr": rep}


def _fit_star_reference(tr_feats: Dict[str, List[torch.Tensor]], n_regimes: int = 4, seed: int = 42) -> Dict[str, Any]:
    """Fit STAR regime-conditioned normal prototypes on train split (zero anomaly labels)."""
    if "repr" in tr_feats:
        r_all = torch.cat(tr_feats["repr"]).numpy().astype(np.float64)
        mean = r_all.mean(axis=0, keepdims=True)
        std = r_all.std(axis=0, keepdims=True).clip(min=1e-4)
        d = np.sqrt(np.mean(((r_all - mean) / std) ** 2, axis=-1))
        return {"mode": "baseline", "mean": mean, "std": std, "d_mean": float(d.mean()), "d_std": float(max(d.std(), 1e-5))}

    state_all = torch.cat(tr_feats["state"]).numpy().astype(np.float64)
    k = min(n_regimes, max(1, len(state_all) // 8))
    if k > 1:
        km = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(state_all)
        labels = km.labels_
        centers = km.cluster_centers_
    else:
        labels = np.zeros(len(state_all), dtype=np.int64)
        centers = state_all.mean(axis=0, keepdims=True)

    # Per-regime covariance diagonal (Mahalanobis) + per-regime graph & complex coherence prototypes
    st_std = np.array([state_all[labels == r].std(axis=0).clip(min=1e-3) if (labels == r).sum() > 2 else state_all.std(axis=0).clip(min=1e-3) for r in range(k)])
    g_all = torch.cat(tr_feats["G"]) if tr_feats.get("G") else None
    coh_all = torch.cat(tr_feats["coh"]) if tr_feats.get("coh") else None
    tau_all = torch.cat(tr_feats["tau"]) if tr_feats.get("tau") else None

    g_proto = [g_all[labels == r].mean(dim=0) if (g_all is not None and (labels == r).any()) else None for r in range(k)]
    coh_proto = [coh_all[labels == r].mean(dim=0) if (coh_all is not None and (labels == r).any()) else None for r in range(k)]
    tau_proto = [tau_all[labels == r].mean(dim=0) if (tau_all is not None and (labels == r).any()) else None for r in range(k)]

    ref: Dict[str, Any] = {
        "mode": "star",
        "k": k,
        "centers": centers,
        "st_std": st_std,
        "g_proto": g_proto,
        "coh_proto": coh_proto,
        "tau_proto": tau_proto,
    }
    # Compute train-split raw scores for unsupervised z-score calibration
    tr_raw = _score_star_factors(
        {
            "xch": torch.cat(tr_feats["xch"]),
            "tf": torch.cat(tr_feats["tf"]),
            "G": g_all,
            "coh": coh_all,
            "tau": tau_all,
            "state": torch.cat(tr_feats["state"]),
        },
        ref,
    )
    ref["stats"] = {name: (float(v.mean()), float(max(v.std(), 1e-5))) for name, v in tr_raw.items()}
    return ref


def _score_star_factors(batch_feats: Dict[str, Any], ref: Dict[str, Any]) -> Dict[str, np.ndarray]:
    if ref["mode"] == "baseline":
        r = batch_feats["repr"].numpy().astype(np.float64)
        d = np.sqrt(np.mean(((r - ref["mean"]) / ref["std"]) ** 2, axis=-1))
        return {"total": (d - ref["d_mean"]) / ref["d_std"]}

    state = batch_feats["state"].numpy().astype(np.float64)
    # Match each sample to nearest normal regime prototype
    dists = np.stack([np.sqrt(np.mean(((state - ref["centers"][r]) / ref["st_std"][r]) ** 2, axis=-1)) for r in range(ref["k"])], axis=-1)
    nearest = np.argmin(dists, axis=-1)
    maha_state = dists[np.arange(len(state)), nearest]

    out: Dict[str, np.ndarray] = {
        "xch": batch_feats["xch"].numpy().astype(np.float64),
        "tf": batch_feats["tf"].numpy().astype(np.float64),
        "state": maha_state,
    }
    # Regime-conditioned Graph + Complex Coherence break
    g = batch_feats.get("G")
    coh = batch_feats.get("coh")
    tau = batch_feats.get("tau")
    if g is not None or coh is not None:
        gb = np.zeros(len(state), dtype=np.float64)
        for i in range(len(state)):
            r = int(nearest[i])
            val = 0.0
            if g is not None and ref["g_proto"][r] is not None:
                gc = g[i].clamp_min(1e-7)
                gr = ref["g_proto"][r].clamp_min(1e-7)
                m = 0.5 * (gc + gr)
                js = 0.5 * (gc * (gc / m).log() + gr * (gr / m).log()).sum().item()
                val += js
            if tau is not None and ref["tau_proto"][r] is not None:
                val += float((tau[i] - ref["tau_proto"][r]).abs().mean().item())
            if coh is not None and ref["coh_proto"][r] is not None:
                # Complex cross-spectral coherence phase+amplitude break!
                val += 2.0 * float((coh[i] - ref["coh_proto"][r]).square().mean().sqrt().item())
            gb[i] = val
        out["graph_break"] = gb
    return out


def _fuse_star_scores(raw_factors: Dict[str, np.ndarray], ref: Dict[str, Any]) -> Dict[str, np.ndarray]:
    if ref["mode"] == "baseline":
        return raw_factors
    z_map = {}
    for name, val in raw_factors.items():
        mu, sd = ref["stats"][name]
        z_map[name] = (val - mu) / sd
    # Non-negative Log-Sum-Exp fusion over active anomaly channels (never diluted by inactive factor!)
    keys = [k for k in ("xch", "tf", "graph_break", "state") if k in z_map]
    mat = np.stack([np.clip(z_map[k], -2.0, 20.0) for k in keys], axis=-1)
    # Emphasize relational/predictive channels without letting inverted noise drag down
    total = np.log(np.mean(np.exp(mat), axis=-1))
    z_map["total"] = total
    return z_map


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
    """Track D-1 (Silent Relational Coupling Anomaly) + Track F (Composite Point/Shape/Contextual Anomaly)."""
    adapter.to(device).eval()
    max_tr = 32 if quick else 512
    max_te = 24 if quick else 256
    train_ds = build_dataset(dataset_name, "train", context_len=context_len, horizon=0, stride=8, seed=seed, max_windows=max_tr)
    test_ds = build_dataset(dataset_name, "test", context_len=context_len, horizon=0, stride=8, seed=seed, max_windows=max_te)

    num_channels = train_ds[0][0].size(-1)
    eff_bs = min(batch_size, 4 if (quick or num_channels > 100) else 16)
    rng = np.random.default_rng(seed)
    n_attack = max(1, round(num_channels * 0.25))
    attack_ch = sorted(rng.choice(num_channels, size=n_attack, replace=False).tolist())
    shift_steps = max(12, context_len // 6)

    tr_acc: Dict[str, List[torch.Tensor]] = {}
    for x, _ in DataLoader(train_ds, batch_size=eff_bs, shuffle=False):
        feats = _compute_star_quad_raw_features(adapter, x, device)
        for k, v in feats.items():
            if v is not None:
                tr_acc.setdefault(k, []).append(v)
    ref = _fit_star_reference(tr_acc, n_regimes=4, seed=seed)

    def _eval_attack(attack_fn) -> Dict[str, float]:
        scores_all: Dict[str, List[np.ndarray]] = {}
        labels_all: List[np.ndarray] = []
        for x, _ in DataLoader(test_ds, batch_size=eff_bs, shuffle=False):
            sc_n = _fuse_star_scores(_score_star_factors(_compute_star_quad_raw_features(adapter, x, device), ref), ref)
            labels_all.append(np.zeros(len(x), dtype=np.int64))
            for k, v in sc_n.items():
                scores_all.setdefault(k, []).append(v)

            x_att = attack_fn(x.clone())
            sc_a = _fuse_star_scores(_score_star_factors(_compute_star_quad_raw_features(adapter, x_att, device), ref), ref)
            labels_all.append(np.ones(len(x), dtype=np.int64))
            for k, v in sc_a.items():
                scores_all.setdefault(k, []).append(v)

        y_true = np.concatenate(labels_all)
        res = {}
        for k, vals in scores_all.items():
            s = np.nan_to_num(np.concatenate(vals), nan=0.0, posinf=1e6, neginf=-1e6)
            res[f"{k}_auroc"] = float(roc_auc_score(y_true, s))
            res[f"{k}_ap"] = float(average_precision_score(y_true, s))
        return res

    # Track D-1: Silent Relational Coupling Attack (exact marginal distribution preserved)
    def _relational_attack(x_att: torch.Tensor) -> torch.Tensor:
        x_att[:, :, attack_ch] = torch.roll(x_att[:, :, attack_ch], shifts=shift_steps, dims=1)
        return x_att

    # Track F: Composite Standard MTSAD (point spike + local contextual drift + high-freq shape burst)
    def _composite_std_attack(x_att: torch.Tensor) -> torch.Tensor:
        t0 = context_len - 48
        # Localized 12-step spike + contextual shift on 20% of channels
        ch_std = x_att[:, :, attack_ch].std(dim=1, keepdim=True).clamp_min(0.5)
        x_att[:, t0 : t0 + 12, attack_ch] += 3.0 * ch_std
        x_att[:, t0 + 12 : t0 + 36, attack_ch] += 1.5 * ch_std * torch.sin(torch.linspace(0, 12.0, 24)).view(1, 24, 1)
        return x_att

    rel_res = _eval_attack(_relational_attack)
    std_res = _eval_attack(_composite_std_attack)
    rel_res["std_mtsad_auroc"] = std_res["total_auroc"]
    rel_res["std_mtsad_ap"] = std_res["total_ap"]
    return rel_res


@torch.no_grad()
def evaluate_track_d_counterfactual_do(
    adapter: SSLAdapter,
    device: torch.device,
    *,
    context_len: int = 336,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, float]:
    """Track D-2: Counterfactual Intervention `do(x_0 += +3.0)` on white-box synthetic causal graph."""
    adapter.to(device).eval()
    test_ds = build_dataset("synthetic", "test", context_len=context_len, horizon=0, stride=16, seed=seed, max_windows=16 if quick else 64)
    desc_deltas, nondesc_deltas = [], []

    for x, meta in DataLoader(test_ds, batch_size=8, shuffle=False):
        x = x.to(device)
        adj = meta["adj"][:, -1]
        b, l, c = x.shape
        base_out = adapter.encode(x, visible_idx=None)["channel_repr"]
        if base_out.ndim != 3:
            return {"descendant_response": 0.0, "non_descendant_response": 0.0, "causal_discrimination_ratio": 0.0}

        src = 0
        x_do = x.clone()
        x_do[:, -24:, src] += 3.0
        cf_out = adapter.encode(x_do, visible_idx=None)["channel_repr"]
        delta = (cf_out - base_out).abs().mean(dim=-1).cpu()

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


@torch.no_grad()
def evaluate_track_e_classification(
    adapter: SSLAdapter,
    dataset_name: str,
    device: torch.device,
    *,
    context_len: int = 336,
    batch_size: int = 32,
    seed: int = 42,
    quick: bool = False,
) -> Dict[str, float]:
    """Track E: Real-World Multivariate Classification derived cleanly from real dataset timestamps.

    Tasks (chronological train/test split, zero leakage, zero external download flakiness):
      - weather (21 ch): 4-class diurnal meteorological regime (00-06 / 06-12 / 12-18 / 18-24)
      - electricity (321 ch): 2-class weekday vs weekend grid load regime
      - traffic (862 ch): 4-class traffic flow regime (Night / Morning Peak / Midday / Evening Peak)
      - ETTh1 / ETTh2 (7 ch): 4-class diurnal load regime
    """
    if dataset_name == "synthetic" or dataset_name not in DATASET_REGISTRY:
        return {}
    info = DATASET_REGISTRY[dataset_name]
    csv_name = str(info["csv"])
    split_mode = str(info["split_mode"])

    frame = pd.read_csv(DATA_ROOT / csv_name)
    if "date" not in frame:
        return {}
    dates = pd.to_datetime(frame.pop("date"), errors="raise", format="mixed")
    order = dates.sort_values(kind="stable").index
    dates = dates.loc[order].reset_index(drop=True)
    raw = frame.loc[order].to_numpy(dtype="float32")

    _, _, train_hi = ltsf_split_bounds(len(raw), "train", context_len, split_mode=split_mode)
    scaler = StandardScaler().fit(raw[:train_hi])
    scaled = torch.from_numpy(scaler.transform(raw).astype("float32"))

    # Construct ground-truth regime label at the end of each window (t = start + context_len - 1)
    if dataset_name == "electricity":
        labels_all = (dates.dt.dayofweek >= 5).astype(np.int64).to_numpy()  # 2-class weekday vs weekend
    else:
        labels_all = (dates.dt.hour // 6).astype(np.int64).to_numpy()  # 4-class diurnal/traffic regime

    adapter.to(device).eval()
    num_channels = scaled.size(-1)
    eff_bs = min(batch_size, 4 if (quick or num_channels > 200) else 32)
    max_tr = 32 if quick else (1024 if num_channels > 200 else 1536)
    max_te = 24 if quick else (384 if num_channels > 200 else 512)

    def _extract_split(split: str, max_w: int):
        lo, hi, _ = ltsf_split_bounds(len(raw), split, context_len, split_mode=split_mode)
        starts = list(range(lo, hi - context_len + 1, 8))
        if len(starts) > max_w:
            idx = np.linspace(0, len(starts) - 1, num=max_w, dtype=int)
            starts = [starts[i] for i in idx]
        feats, ys = [], []
        for s_idx in range(0, len(starts), eff_bs):
            chunk_s = starts[s_idx : s_idx + eff_bs]
            xb = torch.stack([scaled[s : s + context_len] for s in chunk_s], dim=0)
            yb = np.array([labels_all[s + context_len - 1] for s in chunk_s], dtype=np.int64)
            out = adapter.encode(xb.to(device), visible_idx=None)
            feats.append(out["global_repr"].cpu().numpy().astype(np.float64))
            ys.append(yb)
        return np.concatenate(feats, axis=0), np.concatenate(ys, axis=0)

    tr_x, tr_y = _extract_split("train", max_tr)
    te_x, te_y = _extract_split("test", max_te)
    if np.unique(tr_y).size < 2 or np.unique(te_y).size < 2:
        return {}

    # Standardize frozen features before linear classifier (standard TS2Vec/UEA linear probing protocol)
    f_scaler = StandardScaler().fit(tr_x)
    tr_xs = f_scaler.transform(tr_x)
    te_xs = f_scaler.transform(te_x)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(tr_xs, tr_y)
    pred = clf.predict(te_xs)
    return {
        "accuracy": float(accuracy_score(te_y, pred)),
        "macro_f1": float(f1_score(te_y, pred, average="macro")),
        "num_classes": int(np.unique(tr_y).size),
    }
