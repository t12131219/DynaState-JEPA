"""B2: Zero-Retrain Mechanistic Interpretability Extraction & Fig. 5 Generator (Protocol v8).

Loads saved Protocol v8 checkpoints (zero retraining) and extracts:
  1. Latent singular value spectra & effective rank on `synthetic` and `weather`
     comparing DynaState-JEPA v2.1 (Pretrained vs. Rand.) vs. TS-JEPA (Pretrained vs. Rand.).
  2. Learned sparse causal lag-graph routing matrix `G` [C, C] and lag expectations on `weather`
     (21 physical atmospheric sensors).
  3. Multi-slot macro-state specialization (`slot_attn` [4 slots x 21 sensors] & 4x4 slot Gram
     orthogonality matrix) on `weather`.

Usage:
  # On GPU server (extracts JSON from checkpoints):
  PYTHONPATH=.:src python benchmarking/extract_interpretability.py \
      --ckpt-dir benchmarking/results_v8_ltsf/checkpoints \
      --output-dir benchmarking/results_v8_interpretability

  # Locally (renders Fig. 5 from pulled JSON):
  PYTHONPATH=.:src python benchmarking/extract_interpretability.py \
      --plot-only --output-dir benchmarking/results_v8_interpretability
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarking.adapters import build_adapter
from benchmarking.data import build_dataset
from dynastate_jepa.eval.diagnostics import effective_rank, participation_ratio


WEATHER_SHORT_NAMES = [
    "Pres", "Temp", "Tpot", "Tdew", "RH", "VPmax", "VPact", "VPdef",
    "SpecH", "H2OC", "AirDen", "Wind", "MaxW", "WDir", "Rain", "RainS",
    "SWDR", "PAR", "MaxPAR", "Tlog", "OT",
]


def _load_ckpt_adapter(ckpt_path: Path, device: torch.device):
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    adapter = build_adapter(
        payload["model_name"],
        num_channels=int(payload["num_channels"]),
        context_len=int(payload["context_len"]),
        config=dict(payload.get("model_cfg", {})),
        seed=int(payload.get("seed", 42)),
    )
    adapter.restore_weights(payload["state_dict"])
    adapter.to(device).eval()
    return adapter


@torch.no_grad()
def _extract_svd_spectrum(adapter, dataset_name: str, device: torch.device, max_windows: int = 256) -> Dict[str, Any]:
    ds = build_dataset(dataset_name, "test", context_len=336, horizon=0, stride=8, seed=42, max_windows=max_windows)
    feats: List[torch.Tensor] = []
    for batch in DataLoader(ds, batch_size=32, shuffle=False):
        x = batch[0].to(device)
        out = adapter.encode(x, visible_idx=None)
        feats.append(out["global_repr"].float().cpu())
    z = torch.cat(feats, dim=0)
    zc = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(zc).numpy().astype(np.float64)
    s_norm = s / max(float(s[0]), 1e-12)
    energy = (s ** 2) / max(float((s ** 2).sum()), 1e-12)
    return {
        "effective_rank": float(effective_rank(z)),
        "participation_ratio": float(participation_ratio(z)),
        "dim": int(z.size(-1)),
        "singular_values_norm": [float(v) for v in s_norm[:64]],
        "cum_energy": [float(v) for v in np.cumsum(energy)[:64]],
    }


@torch.no_grad()
def _extract_weather_physics(adapter, device: torch.device, max_windows: int = 128) -> Dict[str, Any]:
    ds = build_dataset("weather", "test", context_len=336, horizon=0, stride=16, seed=42, max_windows=max_windows)
    g_sum = None
    slot_attn_sum = None
    gram_sum = None
    count = 0

    for batch in DataLoader(ds, batch_size=16, shuffle=False):
        x = batch[0].to(device)
        rep = adapter.model.encode(x, visible=None, graphs=True)
        g = rep["G"].float().mean(dim=1)  # [B, C, C]
        sa = rep["slot_attn"].float().mean(dim=1)  # [B, M_s, C] (or [B, C, M_s] — check shape!)
        if sa.size(-1) != x.size(-1) and sa.size(-2) == x.size(-1):
            sa = sa.transpose(-1, -2)
        slots = F.normalize(rep["S_L3_slots"].float(), dim=-1)  # [B, P, M_s, d_slow]
        gram = (slots @ slots.transpose(-1, -2)).mean(dim=1)  # [B, M_s, M_s]

        g_sum = g.sum(dim=0) if g_sum is None else g_sum + g.sum(dim=0)
        slot_attn_sum = sa.sum(dim=0) if slot_attn_sum is None else slot_attn_sum + sa.sum(dim=0)
        gram_sum = gram.sum(dim=0) if gram_sum is None else gram_sum + gram.sum(dim=0)
        count += int(x.size(0))

    g_mean = (g_sum / max(1, count)).cpu().numpy()
    sa_mean = (slot_attn_sum / max(1, count)).cpu().numpy()
    gram_mean = (gram_sum / max(1, count)).cpu().numpy()

    # Also record top directed off-diagonal edges
    c = g_mean.shape[0]
    edges = []
    for r in range(c):
        for s in range(c):
            if r != s:
                edges.append((float(g_mean[r, s]), WEATHER_SHORT_NAMES[s], WEATHER_SHORT_NAMES[r]))
    edges.sort(reverse=True)

    return {
        "sensor_names": WEATHER_SHORT_NAMES[:c],
        "graph_G": g_mean.tolist(),
        "slot_attn": sa_mean.tolist(),
        "slot_gram": gram_mean.tolist(),
        "top_edges": [{"source": src, "receiver": rcv, "weight": w} for w, src, rcv in edges[:12]],
        "slot_offdiag_l2": float(np.sqrt(np.mean((gram_mean - np.eye(gram_mean.shape[0])) ** 2))),
    }


def extract_all(ckpt_dir: Path, out_dir: Path, device: torch.device) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Any] = {"spectra": {}, "weather_physics": {}}

    for ds in ("synthetic", "weather"):
        result["spectra"][ds] = {}
        for m in ("dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "tsjepa_random"):
            ckpt = ckpt_dir / f"{ds}__{m}.pt"
            if not ckpt.exists():
                print(f"  [WARN] Missing checkpoint: {ckpt}", flush=True)
                continue
            print(f"  [EXTRACT SVD] {ds} / {m}", flush=True)
            adapter = _load_ckpt_adapter(ckpt, device)
            result["spectra"][ds][m] = _extract_svd_spectrum(adapter, ds, device)
            del adapter
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for m in ("dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random"):
        ckpt = ckpt_dir / f"weather__{m}.pt"
        if ckpt.exists():
            print(f"  [EXTRACT WEATHER PHYSICS] {m}", flush=True)
            adapter = _load_ckpt_adapter(ckpt, device)
            result["weather_physics"][m] = _extract_weather_physics(adapter, device)
            del adapter
            if device.type == "cuda":
                torch.cuda.empty_cache()

    out_path = out_dir / "interp_data.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[B2] Saved interpretability JSON -> {out_path}", flush=True)
    return result


def plot_fig5(data: Dict[str, Any], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.4,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig = plt.figure(figsize=(15.4, 4.7))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.15, 1.05], wspace=0.48)

    # --- Panel A: Latent Singular Value Spectrum (Synthetic) ---
    ax1 = fig.add_subplot(gs[0, 0])
    spec = data["spectra"]["synthetic"]
    flagship_m = "dynastate_v2_2" if "dynastate_v2_2" in spec else "dynastate_v2_1"
    flagship_lbl = "DynaState v2.2 (Pretrained)" if flagship_m == "dynastate_v2_2" else "DynaState v2.1 (Pretrained)"
    style = {
        flagship_m: ("#0B559F", "-", 2.6, flagship_lbl),
        "dynastate_v2_1_random": ("#7F8C8D", "--", 1.8, "DynaState (Rand.)"),
        "tsjepa": ("#D95F02", "-", 2.4, "TS-JEPA (Pretrained)"),
        "tsjepa_random": ("#E6A07C", "--", 1.8, "TS-JEPA (Rand.)"),
    }
    for m, (col, ls, lw, lbl) in style.items():
        if m not in spec:
            continue
        sv = np.array(spec[m]["singular_values_norm"][:48])
        er = spec[m]["effective_rank"]
        ax1.semilogy(np.arange(1, len(sv) + 1), np.maximum(sv, 1e-4), color=col, linestyle=ls, linewidth=lw,
                     label=f"{lbl} (Rank={er:.1f})")
    ax1.set_xlim(1, 48)
    ax1.set_ylim(3e-3, 1.35)
    ax1.set_xlabel("Singular Value Index $i$")
    ax1.set_ylabel(r"Normalized Singular Value $\sigma_i / \sigma_1$ (log)")
    ax1.set_title("(a) Latent Spectrum: Anti-Collapse vs. Collapse")
    ax1.grid(True, which="both", linestyle="--", alpha=0.25)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.9)

    # --- Panel B: Learned Physical Causal Lag-Graph G on Weather (Top-14 Core Physical Sensors) ---
    ax2 = fig.add_subplot(gs[0, 1])
    phys_key = "dynastate_v2_2" if "dynastate_v2_2" in data["weather_physics"] else "dynastate_v2_1"
    phys = data["weather_physics"][phys_key]
    names = phys["sensor_names"]
    g_mat = np.array(phys["graph_G"], dtype=np.float64)
    # Show 14 most interpretable physical atmospheric variables (group thermal, moisture, wind, solar)
    keep_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 14, 16, 17]
    keep_names = [names[i] for i in keep_idx]
    g_sub = g_mat[np.ix_(keep_idx, keep_idx)].copy()
    np.fill_diagonal(g_sub, 0.0)
    im = ax2.imshow(g_sub, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(0.18, float(np.percentile(g_sub, 98))))
    ax2.set_xticks(np.arange(len(keep_names)))
    ax2.set_yticks(np.arange(len(keep_names)))
    ax2.set_xticklabels(keep_names, rotation=48, ha="right", fontsize=7.8)
    ax2.set_yticklabels(keep_names, fontsize=7.8)
    ax2.set_xlabel("Source Sensor (Lag-$\\tau$ Driver)")
    ax2.set_ylabel("Receiver Sensor")
    ax2.set_title("(b) Weather Causal Lag-Graph $G$ (Off-Diag.)")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=7.8)
    cbar.set_label("Routing Weight", fontsize=8.4)

    # --- Panel C: Multi-Slot Specialization Across Weather Sensors + Orthogonality Inset ---
    ax3 = fig.add_subplot(gs[0, 2])
    sa = np.array(phys["slot_attn"], dtype=np.float64)  # [4, 21]
    sa_sub = sa[:, keep_idx]
    # Row-normalize for crisp per-slot relative specialization contrast
    sa_norm = sa_sub / np.maximum(sa_sub.max(axis=1, keepdims=True), 1e-8)
    im3 = ax3.imshow(sa_norm, cmap="PuBu", aspect="auto", vmin=0.0, vmax=1.0)
    ax3.set_xticks(np.arange(len(keep_names)))
    ax3.set_xticklabels(keep_names, rotation=48, ha="right", fontsize=7.8)
    ax3.set_yticks(np.arange(sa.shape[0]))
    ax3.set_yticklabels([f"Slot {k+1}" for k in range(sa.shape[0])], fontsize=8.8, fontweight="bold")
    ax3.set_xlabel("Weather Physical Sensors")
    ax3.set_ylabel("Macro-State Slot ($S_{L3}$)")
    ax3.set_title("(c) 4-Slot PMA Sensor Specialization")
    cbar3 = fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.03)
    cbar3.ax.tick_params(labelsize=7.8)
    cbar3.set_label("Rel. Slot Affinity", fontsize=8.4)

    # Mark peak sensor per slot cleanly without adjacent-cell crowding
    for s_i in range(sa_norm.shape[0]):
        j_peak = int(np.argmax(sa_norm[s_i]))
        ax3.text(j_peak, s_i, "★", ha="center", va="center", color="white", fontsize=11.0, fontweight="bold")

    fig.savefig(fig_dir / "fig5_mechanistic_interpretability.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / "fig5_mechanistic_interpretability.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[B2] Rendered Fig. 5 -> {fig_dir / 'fig5_mechanistic_interpretability.png'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="B2 Mechanistic Interpretability Extraction & Fig. 5")
    parser.add_argument("--ckpt-dir", type=Path, default=ROOT / "benchmarking" / "results_v8_ltsf" / "checkpoints")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "benchmarking" / "results_v8_interpretability")
    parser.add_argument("--fig-dir", type=Path, default=ROOT / "paper_assets" / "figures")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    if args.plot_only:
        data = json.loads((args.output_dir / "interp_data.json").read_text(encoding="utf-8"))
    else:
        data = extract_all(args.ckpt_dir, args.output_dir, torch.device(args.device))
    plot_fig5(data, args.fig_dir)


if __name__ == "__main__":
    main()
