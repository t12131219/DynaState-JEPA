"""Publication-grade vector internal logic diagrams for DynaState-JEPA v2.1.

Generates two complementary top-venue (ICLR/NeurIPS/ICML) figures in PNG (300 DPI),
PDF (vector), and SVG (editable vector):
  1. fig1_overview: End-to-end internal dataflow (colored patch masking grid, Online vs
     Stop-Grad EMA Target Encoder, Decoupled Dual-Stream Cayley Q, Wide-Band Koopman
     Delta-t AdaLN Predictor, Pure-JEPA 5-Term Objective, and 4 Downstream Heads).
  2. fig2_modules: 4-panel internal module logic diagram ((a) Multi-Scale CI Stem &
     Spectral Spine, (b) Sparse Causal Lag-Graph & Dual-Stream Gating, (c) Multi-Slot
     PMA & v2.1 Zero-Init State Feedback, (d) Wide-Band Koopman Δt-AdaLN Predictor).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

# Configure crisp academic typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8,
})

# Harmonious academic palette (inspired by ShuffleMTM / DUET / TS2Vec)
C_SLATE_BG = "#F8FAFC"
C_SLATE_BD = "#475569"
C_BLUE_BG = "#DBEAFE"
C_BLUE_LT = "#EFF6FF"
C_BLUE_BD = "#2563EB"
C_TEAL_BG = "#D1FAE5"
C_TEAL_LT = "#ECFDF5"
C_TEAL_BD = "#059669"
C_AMBER_BG = "#FEF3C7"
C_AMBER_LT = "#FFFBEB"
C_AMBER_BD = "#D97706"
C_PURPLE_BG = "#EDE9FE"
C_PURPLE_LT = "#F5F3FF"
C_PURPLE_BD = "#7C3AED"
C_ROSE_BG = "#FFE4E6"
C_ROSE_LT = "#FFF1F2"
C_ROSE_BD = "#E11D48"
C_GRAY_BG = "#F1F5F9"
C_GRAY_PATCH = "#CBD5E1"
C_INK = "#0F172A"
C_MUTED = "#475569"


def rbox(ax, x, y, w, h, text="", *, fc="#FFFFFF", ec="#334155", lw=1.2,
         ls="-", r=0.14, fontsize=9.0, fontweight="normal", color=C_INK,
         va="center", ha="center", pad_y=0.0, zorder=3, linespacing=1.18):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(
            x + w / 2.0, y + h / 2.0 + pad_y, text,
            ha=ha, va=va, fontsize=fontsize, fontweight=fontweight,
            color=color, zorder=zorder + 1, linespacing=linespacing,
        )
    return patch


def badge(ax, x, y, text="v2.1", fc=C_AMBER_BD, tc="#FFFFFF", fontsize=6.8, zorder=10):
    ax.text(
        x, y, text, ha="center", va="center", fontsize=fontsize,
        fontweight="bold", color=tc, zorder=zorder,
        bbox=dict(boxstyle="round,pad=0.18,rounding_size=0.22", fc=fc, ec="none"),
    )


def op_circle(ax, cx, cy, symbol=r"$\oplus$", r=0.20, fc="#FFFFFF", ec="#1E293B",
              fontsize=10.5, zorder=8):
    c = Circle((cx, cy), r, facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=zorder)
    ax.add_patch(c)
    ax.text(cx, cy - 0.01, symbol, ha="center", va="center", fontsize=fontsize,
            color=C_INK, zorder=zorder + 1)
    return c


def arrow(ax, p1, p2, *, color="#334155", lw=1.25, ls="-", rad=0.0,
          ms=10, style="-|>", zorder=6):
    conn = f"arc3,rad={rad}" if abs(rad) > 1e-6 else "arc3,rad=0"
    a = FancyArrowPatch(
        p1, p2,
        arrowstyle=style, mutation_scale=ms,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=conn, zorder=zorder,
    )
    ax.add_patch(a)
    return a


def poly_arrow(ax, pts, *, color="#334155", lw=1.25, ls="-", ms=10, zorder=6):
    xs = [p[0] for p in pts[:-1]]
    ys = [p[1] for p in pts[:-1]]
    if len(pts) >= 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, lw=lw, ls=ls, zorder=zorder, solid_capstyle="round", solid_joinstyle="round")
        arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, zorder=zorder)


def stop_grad_bars(ax, cx, cy, size=0.19, color=C_PURPLE_BD, lw=1.8, zorder=9):
    for dx in (-0.07, 0.07):
        ax.plot([cx + dx - 0.06, cx + dx + 0.06], [cy - size, cy + size],
                color=color, lw=lw, zorder=zorder)


# =============================================================================
# FIGURE 1: OVERALL INTERNAL ARCHITECTURE & DATAFLOW
# =============================================================================
def draw_fig1_overview(out_paths: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(18.5, 8.6), dpi=300)
    ax.set_xlim(0, 18.5)
    ax.set_ylim(0, 8.6)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    # Title
    ax.text(
        9.25, 8.32,
        "DynaState-JEPA v2.1: Internal Architecture & Decoupled Dual-Stream Pure-JEPA Dataflow",
        ha="center", va="center", fontsize=14.2, fontweight="bold", color=C_INK,
    )

    # -------------------------------------------------------------------------
    # COLUMN 1: Input Waveforms + 3-Mode Colored Patch Masking Grid (x: 0.25..3.35)
    # -------------------------------------------------------------------------
    rbox(ax, 0.25, 5.25, 3.05, 2.75, fc=C_SLATE_BG, ec=C_SLATE_BD, lw=1.2, r=0.16, zorder=1)
    ax.text(1.775, 7.76, r"Multivariate Series $\mathbf{X}\!\in\!\mathbb{R}^{B\times L\times C}$",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK, zorder=4)
    # Draw 4 realistic coupled sensor waveforms inside mini plot
    t = np.linspace(0, 4 * np.pi, 160)
    waves = [
        (0.32 * np.sin(t) + 0.10 * np.sin(3 * t), "#2563EB", 7.22, r"$x^{(1)}$"),
        (0.28 * np.sin(t - 0.6) + 0.08 * np.cos(2.5 * t), "#059669", 6.66, r"$x^{(2)}$"),
        (0.26 * np.sin(t - 1.2) + 0.12 * np.sin(0.5 * t), "#D97706", 6.10, r"$x^{(3)}$"),
        (0.24 * np.cos(t - 0.4) + 0.09 * np.sin(4 * t), "#7C3AED", 5.54, r"$x^{(C)}$"),
    ]
    tx = np.linspace(0.75, 3.12, 160)
    for wv, col, y0, lbl in waves:
        ax.plot(tx, y0 + wv * 0.52, color=col, lw=1.35, zorder=4)
        ax.text(0.50, y0, lbl, ha="center", va="center", fontsize=7.6, color=col, fontweight="bold", zorder=4)

    # Patching & 3-Mode Balanced Masking Grid (ShuffleMTM-style colored tiles)
    rbox(ax, 0.25, 2.25, 3.05, 2.50, fc=C_SLATE_BG, ec=C_SLATE_BD, lw=1.2, r=0.16, zorder=1)
    ax.text(1.775, 4.52, "3-Mode Balanced Patch Masking",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_INK, zorder=4)
    ax.text(1.775, 4.24, r"$\frac{1}{3}$ Random $\cdot$ $\frac{1}{3}$ Time-Block $\cdot$ $\frac{1}{3}$ Cross-Ch",
            ha="center", va="center", fontsize=7.4, color=C_MUTED, zorder=4)

    ch_colors = ["#93C5FD", "#6EE7B7", "#FCD34D", "#C4B5FD"]
    # 4 channels x 7 patches; 0 = masked (grey), 1 = visible (colored)
    mask_grid = [
        [1, 1, 0, 1, 1, 0, 0],
        [1, 1, 1, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],  # cross-channel masked sensor
        [1, 0, 1, 1, 1, 0, 0],
    ]
    gx0, gy0, pw, ph, gap = 0.62, 3.68, 0.31, 0.26, 0.04
    for r_i, row in enumerate(mask_grid):
        yc = gy0 - r_i * (ph + 0.08)
        ax.text(0.45, yc + ph / 2, rf"$c_{r_i+1}$" if r_i < 3 else r"$c_C$",
                ha="center", va="center", fontsize=7.2, color=C_MUTED, zorder=4)
        for p_i, vis in enumerate(row):
            xc = gx0 + p_i * (pw + gap)
            fc = ch_colors[r_i] if vis else C_GRAY_PATCH
            ec = "#334155" if vis else "#94A3B8"
            rect = Rectangle((xc, yc), pw, ph, facecolor=fc, edgecolor=ec, lw=0.7, zorder=4)
            ax.add_patch(rect)
    # Legend for visible vs masked
    ax.add_patch(Rectangle((0.68, 2.38), 0.22, 0.15, fc="#93C5FD", ec="#334155", lw=0.7, zorder=4))
    ax.text(0.97, 2.455, "Visible", ha="left", va="center", fontsize=7.0, color=C_INK, zorder=4)
    ax.add_patch(Rectangle((1.80, 2.38), 0.22, 0.15, fc=C_GRAY_PATCH, ec="#94A3B8", lw=0.7, zorder=4))
    ax.text(2.09, 2.455, "Masked Target", ha="left", va="center", fontsize=7.0, color=C_MUTED, zorder=4)

    # Arrow X -> Masking
    arrow(ax, (1.775, 5.25), (1.775, 4.77), color=C_SLATE_BD, lw=1.35)
    # Unmasked X direct dashed bypass from X box (left side!) -> EMA Target Encoder (no crossing!)
    poly_arrow(
        ax,
        [(0.25, 6.55), (0.08, 6.55), (0.08, 1.12), (3.85, 1.12)],
        color=C_PURPLE_BD, lw=1.35, ls="--", ms=10,
    )
    ax.text(1.92, 1.30, r"Full Unmasked $\mathbf{X}$ (No Masking)",
            ha="center", va="center", fontsize=7.6, color=C_PURPLE_BD, fontweight="bold", zorder=7)

    # -------------------------------------------------------------------------
    # COLUMN 2: Online Encoder (Top-Center, x: 3.85..10.45, y: 2.35..8.00)
    # -------------------------------------------------------------------------
    rbox(ax, 3.85, 2.35, 6.60, 5.65, fc="#FAFCFF", ec=C_BLUE_BD, lw=1.35, ls="--", r=0.18, zorder=1)
    ax.text(7.15, 7.80, "Online Encoder  (Decoupled Dual-Stream Pure-JEPA Spine)",
            ha="center", va="center", fontsize=9.8, fontweight="bold", color=C_BLUE_BD, zorder=4)

    # Masked visible input arrow into Online Encoder
    poly_arrow(ax, [(3.30, 3.55), (3.58, 3.55), (3.58, 7.12), (4.10, 7.12)],
               color=C_SLATE_BD, lw=1.35, ms=10)
    ax.text(3.58, 5.45, "Masked\nVisible", ha="center", va="center", fontsize=7.0,
            color=C_MUTED, bbox=dict(fc="#FFFFFF", ec="none", pad=1.0), zorder=7)

    # Stage 0: RevIN + Stem
    rbox(ax, 4.10, 6.72, 2.55, 0.80,
         "Soft-Floor RevIN (0.05)\n+ Multi-Scale CI Stem",
         fc=C_SLATE_BG, ec=C_SLATE_BD, lw=1.1, fontsize=7.8, fontweight="bold")
    # Stage 1: CI Temporal-Spectral
    rbox(ax, 7.25, 6.72, 2.75, 0.80,
         "Stage 1: CI Temporal-Spectral\n3× Trans. + AC FFT Residual",
         fc=C_BLUE_LT, ec=C_BLUE_BD, lw=1.1, fontsize=7.8, fontweight="bold")
    arrow(ax, (6.65, 7.12), (7.25, 7.12), color=C_INK, lw=1.2)
    ax.text(6.95, 7.28, r"$\mathbf{tok}$", ha="center", va="center", fontsize=7.6, color=C_INK, zorder=7)

    # Stage 2: Sparse Causal Lag-Graph
    rbox(ax, 4.10, 5.56, 5.90, 0.72,
         r"Stage 2: Sparse Causal Lag-Graph Attention  (2 Layers, Top-$K$ Innovation Graph $\mathbf{G}, \hat{\boldsymbol{\tau}}$)",
         fc=C_TEAL_LT, ec=C_TEAL_BD, lw=1.15, fontsize=7.8, fontweight="bold")
    # Route h_L1 down into Stage 2 (plus skip to dual gates)
    poly_arrow(ax, [(8.62, 6.72), (8.62, 6.46), (7.05, 6.46), (7.05, 6.28)], color=C_BLUE_BD, lw=1.2)
    ax.text(8.88, 6.53, r"$\mathbf{h}_{L1}$", ha="left", va="center", fontsize=7.8, color=C_BLUE_BD, fontweight="bold", zorder=7)

    # Dual-Stream Decoupled Gating + Cayley Q
    # Upper Stream (Blue - Fast CI)
    rbox(ax, 4.10, 4.46, 5.90, 0.76, fc=C_BLUE_LT, ec=C_BLUE_BD, lw=1.1, r=0.12, zorder=2)
    ax.text(4.22, 5.07, "CI-Protected Fast Stream", ha="left", va="center", fontsize=7.1, fontweight="bold", color=C_BLUE_BD, zorder=5)
    rbox(ax, 4.25, 4.55, 1.55, 0.38, r"$\alpha$-Gate (init $-2.0$)", fc="#FFFFFF", ec=C_BLUE_BD, lw=0.95, fontsize=7.2)
    rbox(ax, 6.25, 4.55, 1.45, 0.38, r"Cayley Orth. $\mathbf{Q}$", fc="#FFFFFF", ec=C_BLUE_BD, lw=0.95, fontsize=7.2, fontweight="bold")
    rbox(ax, 8.18, 4.55, 1.65, 0.38, r"$\mathbf{z}_{\mathrm{fast}}$ ($d=80$)", fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.0, fontsize=7.6, fontweight="bold")
    arrow(ax, (5.80, 4.74), (6.25, 4.74), color=C_BLUE_BD, lw=1.1, ms=8)
    ax.text(6.02, 4.88, r"$\mathbf{h}_{L2}$", ha="center", va="center", fontsize=7.1, color=C_BLUE_BD, zorder=7)
    arrow(ax, (7.70, 4.74), (8.18, 4.74), color=C_BLUE_BD, lw=1.1, ms=8)

    # Lower Stream (Teal - Coupled Slow World-State)
    rbox(ax, 4.10, 3.44, 5.90, 0.84, fc=C_TEAL_LT, ec=C_TEAL_BD, lw=1.1, r=0.12, zorder=2)
    ax.text(4.22, 4.13, "Coupled World-State Slow Stream", ha="left", va="center", fontsize=7.1, fontweight="bold", color=C_TEAL_BD, zorder=5)
    rbox(ax, 4.25, 3.53, 1.45, 0.42, r"$\beta$-Gate (init $-0.5$)", fc="#FFFFFF", ec=C_TEAL_BD, lw=0.95, fontsize=7.1)
    rbox(ax, 5.96, 3.53, 1.25, 0.42, r"Cayley $\mathbf{Q}$", fc="#FFFFFF", ec=C_TEAL_BD, lw=0.95, fontsize=7.1, fontweight="bold")
    rbox(ax, 7.45, 3.53, 1.18, 0.42, r"$\mathbf{z}_{\mathrm{slow}}^{\mathrm{pure}}$ (48)", fc=C_AMBER_BG, ec=C_AMBER_BD, lw=1.05, fontsize=7.1, fontweight="bold")
    badge(ax, 8.54, 4.02, "v2.1", fontsize=6.0)
    rbox(ax, 8.85, 3.53, 1.05, 0.42, r"$+$Stat$\to\mathbf{z}_{\mathrm{slow}}$", fc=C_TEAL_BG, ec=C_TEAL_BD, lw=0.95, fontsize=6.7)
    arrow(ax, (5.70, 3.74), (5.96, 3.74), color=C_TEAL_BD, lw=1.05, ms=7)
    arrow(ax, (7.21, 3.74), (7.45, 3.74), color=C_TEAL_BD, lw=1.05, ms=7)
    arrow(ax, (8.63, 3.74), (8.85, 3.74), color=C_TEAL_BD, lw=1.05, ms=7)

    # Stage 2 -> alpha & beta gates
    poly_arrow(ax, [(4.95, 5.56), (4.95, 5.22)], color=C_TEAL_BD, lw=1.15, ms=8)
    poly_arrow(ax, [(4.10, 5.92), (3.96, 5.92), (3.96, 3.74), (4.25, 3.74)], color=C_TEAL_BD, lw=1.1, ms=8)
    ax.text(5.26, 5.39, r"$\mathbf{h}_{2,\mathrm{raw}}$", ha="left", va="center", fontsize=7.2, color=C_TEAL_BD, zorder=7)

    # Bottom row inside Online Encoder: Multi-Slot PMA + v2.1 Zero-Init Feedback
    rbox(ax, 4.10, 2.52, 2.60, 0.72,
         r"Multi-Slot Attentive PMA ($M_s\!=\!4$)" "\n" r"$\mathbf{S}_{L3}^{\mathrm{slots}}, \mathbf{S}_{\mathrm{global}}^{\mathrm{slots}}$",
         fc=C_TEAL_BG, ec=C_TEAL_BD, lw=1.1, fontsize=7.3, fontweight="bold")
    rbox(ax, 7.05, 2.52, 2.40, 0.72,
         r"Zero-Init State Feedback" "\n" r"$\mathbf{S}_{L3}^{\mathrm{pure}}\!\to\!\mathrm{LN}\!\to\!\mathrm{Proj}\!\cdot\!\tanh(g_{\mathrm{fb}}\!=\!0)$",
         fc=C_AMBER_LT, ec=C_AMBER_BD, lw=1.15, fontsize=6.9, fontweight="bold")
    badge(ax, 7.30, 3.24, "v2.1", fontsize=6.2)
    op_circle(ax, 10.02, 2.88, r"$\oplus$", r=0.19, fc=C_AMBER_BG, ec=C_AMBER_BD, fontsize=10.5)
    # Arrows into PMA & Feedback & residual add with h_L2
    poly_arrow(ax, [(9.38, 3.53), (9.38, 3.35), (5.40, 3.35), (5.40, 3.24)], color=C_TEAL_BD, lw=1.05, ms=8)
    poly_arrow(ax, [(8.04, 3.53), (8.04, 3.24)], color=C_AMBER_BD, lw=1.1, ms=8)
    arrow(ax, (9.45, 2.88), (9.83, 2.88), color=C_AMBER_BD, lw=1.15, ms=8)
    # h_L2 skip into (+) -> h_out
    poly_arrow(ax, [(6.02, 4.55), (6.02, 4.35), (10.22, 4.35), (10.22, 3.07), (10.02, 3.07)],
               color=C_BLUE_BD, lw=1.05, ls=":", ms=7)
    ax.text(10.02, 2.48, r"$\mathbf{h}_{\mathrm{out}}$", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=C_BLUE_BD, zorder=8)

    # -------------------------------------------------------------------------
    # BOTTOM CENTER: EMA Target Encoder (x: 3.85..10.45, y: 0.45..1.80)
    # -------------------------------------------------------------------------
    rbox(ax, 3.85, 0.45, 6.60, 1.35, fc=C_PURPLE_LT, ec=C_PURPLE_BD, lw=1.35, ls="--", r=0.16, zorder=1)
    ax.text(7.15, 1.50, "EMA Target Encoder  (Stop-Gradient, target_mode=True, Stat-Free)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_PURPLE_BD, zorder=4)
    ax.text(7.15, 1.08,
            r"Frozen Copy of Online Encoder  $\cdot$  $\theta_{\mathrm{ema}} \leftarrow m\,\theta_{\mathrm{ema}} + (1-m)\,\theta$  ($m: 0.985\!\to\!0.999$)",
            ha="center", va="center", fontsize=7.6, color=C_INK, zorder=4)
    ax.text(7.15, 0.68,
            r"Multi-Depth Targets:  $\mathrm{LN}(\mathbf{tok}),\ \mathrm{LN}(\mathbf{h}_{L1}),\ \mathrm{LN}([\mathbf{z}_{\mathrm{slow}}^{\mathrm{pure}}, \mathbf{z}_{\mathrm{fast}}]),\ \mathrm{LN}(\mathbf{S}_{L3}^{\mathrm{slots}})$",
            ha="center", va="center", fontsize=7.5, color=C_PURPLE_BD, fontweight="bold", zorder=4)

    # Vertical dashed EMA update link between Online Encoder and EMA Target Encoder
    arrow(ax, (6.50, 2.35), (6.50, 1.80), color="#EA580C", lw=1.45, ls="--", ms=10)
    ax.text(7.25, 2.08, "EMA Update", ha="center", va="center", fontsize=7.4,
            fontweight="bold", color="#EA580C", bbox=dict(fc="#FFFFFF", ec="none", pad=1.0), zorder=7)

    # -------------------------------------------------------------------------
    # COLUMN 3: Pure-JEPA Predictor & 5-Term Objective (x: 11.00..15.10)
    # -------------------------------------------------------------------------
    # Top Box: Predictor (y: 4.55..8.00)
    rbox(ax, 11.00, 4.55, 4.10, 3.45, fc=C_ROSE_LT, ec=C_ROSE_BD, lw=1.3, r=0.16, zorder=1)
    ax.text(13.05, 7.78, "Pure-JEPA Latent Predictor",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=C_ROSE_BD, zorder=4)

    rbox(ax, 11.22, 6.76, 3.66, 0.74,
         "Subspace Binding\n" r"Slot-Affinity $\mathbf{S}_{L3}$ + Fallback $\mathbf{z}_{\mathrm{fast}}$",
         fc="#FFFFFF", ec=C_ROSE_BD, lw=1.05, fontsize=7.6, fontweight="bold")
    rbox(ax, 11.22, 5.64, 3.66, 0.88,
         r"Wide-Band Structured Koopman" "\n"
         r"$\omega\!\in\![0.05,\pi]$ + $\Delta t$-AdaLN Cross-Attn" "\n"
         "(Permutation-Equivariant)",
         fc=C_AMBER_LT, ec=C_AMBER_BD, lw=1.2, fontsize=7.4, fontweight="bold")
    badge(ax, 14.74, 6.50, "v2.1", fontsize=6.4)
    rbox(ax, 11.22, 4.72, 3.66, 0.68,
         "Multi-Depth Latent Heads\n" r"Predicts: $\hat{\mathbf{z}},\ \hat{\mathbf{h}}_{L1},\ \widehat{\mathbf{tok}},\ \widehat{\mathbf{ctx}}$",
         fc="#FFFFFF", ec=C_ROSE_BD, lw=1.05, fontsize=7.6, fontweight="bold")

    arrow(ax, (13.05, 6.76), (13.05, 6.52), color=C_ROSE_BD, lw=1.15, ms=8)
    arrow(ax, (13.05, 5.64), (13.05, 5.40), color=C_ROSE_BD, lw=1.15, ms=8)

    # Bottom Box: 5-Term Objective (y: 0.45..4.05)
    rbox(ax, 11.00, 0.45, 4.10, 3.60, fc=C_ROSE_LT, ec=C_ROSE_BD, lw=1.35, r=0.16, zorder=1)
    ax.text(13.05, 3.82, "Minimalist 5-Term Pure-JEPA Loss",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color=C_ROSE_BD, zorder=4)
    badge(ax, 13.05, 3.48, "100% Pure JEPA · Zero Pixel Recon", fc=C_ROSE_BD, tc="#FFFFFF", fontsize=6.8)

    loss_items = [
        (r"$\mathcal{L}_{\mathrm{pred}}$: Multi-Depth Masked Smooth-L1", False, 3.04),
        (r"$\mathcal{L}_{\mathrm{ctx}}$: Distance-Weighted Context Loss", False, 2.52),
        (r"$\mathcal{L}_{\mathrm{slot}}+\mathcal{L}_{\mathrm{ortho}}$: EMA Slot Align & Ortho.", False, 2.00),
        (r"$\mathcal{L}_{\mathrm{SIGReg}}$: Calibrated Small-Batch SIGReg", True, 1.44),
        (r"$\mathcal{L}_{\mathrm{disp}}$: Stat-Free Koopman Displacement", True, 0.88),
    ]
    for ltxt, is_v21, ly in loss_items:
        fc_l = C_AMBER_LT if is_v21 else "#FFFFFF"
        ec_l = C_AMBER_BD if is_v21 else "#FDA4AF"
        rbox(ax, 11.20, ly - 0.21, 3.70, 0.42, ltxt, fc=fc_l, ec=ec_l, lw=0.95, fontsize=7.3,
             ha="center", color=C_INK)
        if is_v21:
            badge(ax, 14.74, ly + 0.16, "v2.1", fontsize=5.8)

    # Connections: Online Encoder -> Predictor, Predictor -> Loss, EMA -> Loss (with // stop-grad)
    poly_arrow(ax, [(10.45, 4.74), (10.72, 4.74), (10.72, 7.13), (11.22, 7.13)],
               color=C_INK, lw=1.3, ms=10)
    arrow(ax, (13.05, 4.72), (13.05, 4.05), color=C_ROSE_BD, lw=1.4, ms=11)
    arrow(ax, (10.45, 1.12), (11.00, 1.12), color=C_PURPLE_BD, lw=1.4, ms=10)
    stop_grad_bars(ax, 10.68, 1.12, size=0.17, color=C_PURPLE_BD, lw=1.9)

    # -------------------------------------------------------------------------
    # COLUMN 4: Unified Downstream Capabilities (x: 15.55..18.25, y: 0.45..7.95)
    # -------------------------------------------------------------------------
    ax.text(16.90, 7.82, "Unified Downstream Tasks\n(Single Pretrained Backbone)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=C_INK)

    tasks = [
        ("1. LTSF Forecasting", r"$\mathbf{h}_{\mathrm{out}} \to$ Flatten-Patch" "\n" r"Linear Head $+\ \mathrm{RevIN}^{-1}$",
         C_BLUE_LT, C_BLUE_BD, 5.95),
        ("2. UEA Classification", r"980-D Perm.-Invariant" "\n" r"($\mathbf{S}_{L3}, \mathbf{S}_{\mathrm{glob}}$, Pyramids, $\mathbf{h}_{L1}$)",
         C_TEAL_LT, C_TEAL_BD, 4.25),
        ("3. Zero-Head Anomaly Det.", "4-Block Contiguous\nMulti-Depth JEPA Surprise",
         C_ROSE_LT, C_ROSE_BD, 2.55),
        ("4. World-Model Moat", r"Virtual Sensing ($\mathrm{OOD}_{\mathrm{var}}$)" "\nMulti-Step AR Rollout",
         C_PURPLE_LT, C_PURPLE_BD, 0.85),
    ]
    for title, desc, fc_t, ec_t, ty in tasks:
        rbox(ax, 15.55, ty, 2.70, 1.32, fc=fc_t, ec=ec_t, lw=1.2, r=0.14, zorder=2)
        ax.text(16.90, ty + 1.00, title, ha="center", va="center", fontsize=8.0, fontweight="bold", color=ec_t, zorder=4)
        ax.text(16.90, ty + 0.45, desc, ha="center", va="center", fontsize=7.2, color=C_INK, zorder=4, linespacing=1.22)

    # Clean vertical bus from Online Encoder & Predictor to Downstream Tasks
    # h_out / S_L3 bus at x=15.32
    poly_arrow(ax, [(10.22, 2.88), (10.72, 2.88), (10.72, 4.30), (15.32, 4.30), (15.32, 6.61), (15.55, 6.61)],
               color=C_BLUE_BD, lw=1.2, ms=9)
    ax.text(11.90, 4.41, r"$\mathbf{h}_{\mathrm{out}},\ \mathbf{S}_{L3},\ \mathbf{h}_{L1}$",
            ha="center", va="center", fontsize=7.2, color=C_BLUE_BD, fontweight="bold",
            bbox=dict(fc="#FFFFFF", ec="none", pad=0.8), zorder=8)
    poly_arrow(ax, [(15.32, 4.91), (15.55, 4.91)], color=C_TEAL_BD, lw=1.2, ms=9)
    poly_arrow(ax, [(15.10, 5.06), (15.38, 5.06), (15.38, 3.21), (15.55, 3.21)], color=C_ROSE_BD, lw=1.15, ms=9)
    poly_arrow(ax, [(15.32, 4.30), (15.32, 1.51), (15.55, 1.51)], color=C_PURPLE_BD, lw=1.15, ms=9)

    plt.tight_layout(pad=0.2)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


# =============================================================================
# FIGURE 2: 4-PANEL INTERNAL MODULE LOGIC DIAGRAM (DUET Fig. 5 STYLE)
# =============================================================================
def draw_fig2_modules(out_paths: list[Path]) -> None:
    fig, ax = plt.subplots(figsize=(20.0, 7.6), dpi=300)
    ax.set_xlim(0, 20.0)
    ax.set_ylim(0, 7.6)
    ax.axis("off")
    fig.patch.set_facecolor("#FFFFFF")

    ax.text(
        10.0, 7.36,
        "DynaState-JEPA v2.1 — Internal Logic of Core Modules (Bottom-to-Top Tensor Flow)",
        ha="center", va="center", fontsize=13.8, fontweight="bold", color=C_INK,
    )

    panel_w = 4.58
    xs = [0.24, 5.20, 10.16, 15.12]
    captions = [
        "(a) Multi-Scale CI Stem & Spectral Spine",
        "(b) Sparse Causal Lag-Graph & Dual-Stream",
        "(c) Multi-Slot PMA & v2.1 State Feedback",
        "(d) Wide-Band Koopman Δt-AdaLN Predictor",
    ]
    for x0, cap in zip(xs, captions):
        rbox(ax, x0, 0.56, panel_w, 6.52, fc="#F8FAFC", ec="#475569", lw=1.15, r=0.14, zorder=1)
        ax.text(x0 + panel_w / 2.0, 0.25, cap, ha="center", va="center",
                fontsize=9.4, fontweight="bold", color=C_INK)

    # =========================================================================
    # PANEL (a): Multi-Scale CI Stem & Spectral Spine (x0 = 0.24)
    # =========================================================================
    x0 = xs[0]
    cx = x0 + panel_w / 2.0
    # Input waveform box at bottom
    rbox(ax, x0 + 0.55, 0.78, 3.48, 0.58, fc="#FFFFFF", ec=C_SLATE_BD, lw=1.0, r=0.08, zorder=2)
    tx = np.linspace(x0 + 1.15, x0 + 3.88, 120)
    tt = np.linspace(0, 5 * np.pi, 120)
    ax.plot(tx, 1.07 + 0.16 * np.sin(tt) + 0.06 * np.cos(3.2 * tt), color=C_BLUE_BD, lw=1.2, zorder=4)
    ax.text(x0 + 0.84, 1.07, r"$x^{(c)}$", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_INK, zorder=4)

    # Soft-Floor RevIN
    rbox(ax, x0 + 0.65, 1.60, 3.28, 0.44,
         r"Soft-Floor RevIN ($\sigma_{\min}=0.05$, clamp $\pm 30$)",
         fc="#E2E8F0", ec=C_SLATE_BD, lw=1.0, fontsize=7.3, fontweight="bold")
    arrow(ax, (cx, 1.36), (cx, 1.60), lw=1.15, ms=8)

    # 4 parallel stem branches
    bx = [x0 + 0.22, x0 + 1.33, x0 + 2.44, x0 + 3.48]
    bw = [1.02, 1.02, 0.96, 0.90]
    # Branch 1: Decomp -> Dilated TCN
    rbox(ax, bx[0], 2.32, bw[0], 0.44, "MovAvg\nDecomp", fc=C_AMBER_BG, ec=C_AMBER_BD, lw=0.9, fontsize=6.6)
    rbox(ax, bx[0], 3.00, bw[0], 0.52, "Dilated\nTCN (T+S)", fc=C_BLUE_BG, ec=C_BLUE_BD, lw=0.95, fontsize=6.6, fontweight="bold")
    arrow(ax, (bx[0] + bw[0] / 2, 2.76), (bx[0] + bw[0] / 2, 3.00), lw=0.95, ms=7)
    # Branch 2: Raw Patch
    rbox(ax, bx[1], 2.32, bw[1], 0.44, "Raw Patch\nLinear+LN", fc=C_BLUE_LT, ec=C_BLUE_BD, lw=0.9, fontsize=6.4)
    rbox(ax, bx[1], 3.00, bw[1], 0.52, r"$\otimes\ g_{\mathrm{raw}}$" "\n(0.5)", fc="#FFFFFF", ec=C_BLUE_BD, lw=0.9, fontsize=6.8)
    arrow(ax, (bx[1] + bw[1] / 2, 2.76), (bx[1] + bw[1] / 2, 3.00), lw=0.95, ms=7)
    # Branch 3: 1st-Diff
    rbox(ax, bx[2], 2.32, bw[2], 0.44, "1st-Order\nDiff Linear", fc=C_TEAL_LT, ec=C_TEAL_BD, lw=0.9, fontsize=6.4)
    rbox(ax, bx[2], 3.00, bw[2], 0.52, r"$\otimes\ g_{\mathrm{diff}}$" "\n(init 0)", fc="#FFFFFF", ec=C_TEAL_BD, lw=0.9, fontsize=6.6)
    arrow(ax, (bx[2] + bw[2] / 2, 2.76), (bx[2] + bw[2] / 2, 3.00), lw=0.95, ms=7)
    # Branch 4: Micro-TCN
    rbox(ax, bx[3], 2.32, bw[3], 0.44, "Causal\nMicroTCN", fc=C_PURPLE_LT, ec=C_PURPLE_BD, lw=0.9, fontsize=6.3)
    rbox(ax, bx[3], 3.00, bw[3], 0.52, r"$\otimes\ g_{\mathrm{mic}}$" "\n(init 0)", fc="#FFFFFF", ec=C_PURPLE_BD, lw=0.9, fontsize=6.5)
    arrow(ax, (bx[3] + bw[3] / 2, 2.76), (bx[3] + bw[3] / 2, 3.00), lw=0.95, ms=7)

    # Fan-out from RevIN to 4 branches
    for i in range(4):
        mx = bx[i] + bw[i] / 2
        poly_arrow(ax, [(cx, 2.04), (cx, 2.16), (mx, 2.16), (mx, 2.32)], lw=0.95, ms=7)

    # Sum (+) -> tok
    op_circle(ax, cx, 3.92, r"$\oplus$", r=0.18, fc="#FFFFFF", ec=C_INK, fontsize=10.5)
    for i in range(4):
        mx = bx[i] + bw[i] / 2
        poly_arrow(ax, [(mx, 3.52), (mx, 3.68), (cx, 3.68), (cx, 3.74)], lw=0.95, ms=7)
    ax.text(cx + 0.44, 3.92, r"$\mathbf{tok}$", ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_INK)

    # 3x Temporal Transformer Block
    rbox(ax, x0 + 0.55, 4.38, 3.48, 0.58,
         "3× Temporal Transformer Block\n(Pre-LN MHSA + GELU FFN + Drop 0.1)",
         fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.05, fontsize=7.3, fontweight="bold")
    arrow(ax, (cx, 4.10), (cx, 4.38), lw=1.15, ms=8)

    # AC Spectral Periodic Residual (with mini FFT amplitude spectrum plot!)
    rbox(ax, x0 + 0.42, 5.24, 2.72, 0.96, fc="#FFFFFF", ec=C_TEAL_BD, lw=1.05, r=0.10, zorder=2)
    ax.text(x0 + 1.78, 6.04, "AC Spectral Residual (rFFT → Filter → irFFT)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color=C_TEAL_BD, zorder=4)
    # Mini FFT spectrum bar/curve
    fx = np.linspace(x0 + 0.62, x0 + 2.94, 48)
    fy = 5.36 + 0.46 * (np.exp(-((fx - (x0 + 1.25)) / 0.18) ** 2) + 0.72 * np.exp(-((fx - (x0 + 2.15)) / 0.15) ** 2) + 0.12 * np.abs(np.sin(18 * fx)))
    ax.fill_between(fx, 5.36, fy, color=C_TEAL_BG, alpha=0.85, zorder=3)
    ax.plot(fx, fy, color=C_TEAL_BD, lw=1.15, zorder=4)
    ax.plot([x0 + 0.60, x0 + 2.98], [5.36, 5.36], color=C_MUTED, lw=0.7, zorder=4)

    op_circle(ax, x0 + 3.76, 5.72, r"$\oplus$", r=0.18, fc="#FFFFFF", ec=C_INK, fontsize=10.5)
    arrow(ax, (x0 + 1.78, 4.96), (x0 + 1.78, 5.24), lw=1.05, ms=8)
    arrow(ax, (x0 + 3.14, 5.72), (x0 + 3.58, 5.72), color=C_TEAL_BD, lw=1.1, ms=8)
    # Residual skip around spectral
    poly_arrow(ax, [(x0 + 3.76, 4.96), (x0 + 3.76, 5.54)], color=C_BLUE_BD, lw=1.1, ms=8)

    # Output h_L1
    rbox(ax, x0 + 1.05, 6.46, 2.48, 0.44, r"CI Spine Output  $\mathbf{h}_{L1}\!\in\!\mathbb{R}^{B\times C\times P\times D}$",
         fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.1, fontsize=7.6, fontweight="bold")
    poly_arrow(ax, [(x0 + 3.76, 5.90), (x0 + 3.76, 6.26), (cx, 6.26), (cx, 6.46)], color=C_INK, lw=1.15, ms=8)

    # =========================================================================
    # PANEL (b): Sparse Causal Lag-Graph & Dual-Stream Gating (x0 = 5.20)
    # =========================================================================
    x0 = xs[1]
    cx = x0 + panel_w / 2.0

    # Bottom inputs: h_L1 & Raw Innovations
    rbox(ax, x0 + 0.25, 0.80, 1.92, 0.48, r"CI Tokens $\mathbf{h}_{L1}$",
         fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.0, fontsize=7.6, fontweight="bold")
    rbox(ax, x0 + 2.40, 0.80, 1.92, 0.48, r"Causal Innovations $\Delta\mathbf{x}$",
         fc=C_TEAL_LT, ec=C_TEAL_BD, lw=1.0, fontsize=7.4, fontweight="bold")

    # Lag Shift Bank + Top-K Sparse Causal Graph G (with 6x6 sparse heatmap visual!)
    rbox(ax, x0 + 0.25, 1.62, 4.08, 1.48, fc="#FFFFFF", ec=C_TEAL_BD, lw=1.1, r=0.10, zorder=2)
    ax.text(x0 + 2.29, 2.94, r"Sparse Causal Lag-Graph Attention ($\tau \in \{0,\dots,W\}$)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_TEAL_BD, zorder=4)
    # Left sub-box: Lag Shift Bank & Q/K/V
    rbox(ax, x0 + 0.40, 1.76, 2.15, 0.96,
         r"Lag-Shifted Bank $\mathbf{h}_{t-\tau}$" "\n"
         r"Dual-Band Spectral Score" "\n"
         r"Top-$K$ Masked Cross-Ch Attn",
         fc=C_TEAL_LT, ec=C_TEAL_BD, lw=0.85, fontsize=6.7)
    # Right visual: 6x6 sparse lag adjacency matrix G
    rng = np.random.default_rng(7)
    G_mat = np.zeros((6, 6))
    for rr in range(6):
        cols = rng.choice([c for c in range(6) if c != rr], size=2, replace=False)
        G_mat[rr, cols] = rng.uniform(0.45, 0.98, size=2)
    mx0, my0, msz = x0 + 2.86, 1.82, 0.165
    for rr in range(6):
        for cc in range(6):
            val = G_mat[rr, cc]
            fc_m = plt.cm.YlGn(0.12 + 0.78 * val) if val > 0 else "#F1F5F9"
            ax.add_patch(Rectangle((mx0 + cc * msz, my0 + (5 - rr) * msz), msz - 0.015, msz - 0.015,
                                   fc=fc_m, ec="#CBD5E1", lw=0.4, zorder=4))
    ax.text(mx0 + 3 * msz, my0 - 0.10, r"Sparse $\mathbf{G}, \hat{\boldsymbol{\tau}}$",
            ha="center", va="center", fontsize=6.8, color=C_TEAL_BD, fontweight="bold", zorder=5)

    arrow(ax, (x0 + 1.21, 1.28), (x0 + 1.21, 1.62), color=C_BLUE_BD, lw=1.1, ms=8)
    arrow(ax, (x0 + 3.36, 1.28), (x0 + 3.36, 1.62), color=C_TEAL_BD, lw=1.1, ms=8)

    # Decoupled Dual-Stream Gating (alpha left, beta right)
    # Difference h_2raw - h_L1 routed to two parallel gates
    rbox(ax, x0 + 0.30, 3.46, 1.88, 0.56,
         r"$\alpha$-Gate: $\sigma(g_\alpha)$" "\n" r"(init $-2.0$, CI-Safe)",
         fc=C_BLUE_LT, ec=C_BLUE_BD, lw=1.0, fontsize=7.0, fontweight="bold")
    rbox(ax, x0 + 2.40, 3.46, 1.88, 0.56,
         r"$\beta$-Gate: $\sigma(g_\beta)$" "\n" r"(init $-0.5$, Coupled)",
         fc=C_TEAL_LT, ec=C_TEAL_BD, lw=1.0, fontsize=7.0, fontweight="bold")
    poly_arrow(ax, [(cx, 3.10), (cx, 3.28), (x0 + 1.24, 3.28), (x0 + 1.24, 3.46)], color=C_TEAL_BD, lw=1.1, ms=8)
    poly_arrow(ax, [(cx, 3.28), (x0 + 3.34, 3.28), (x0 + 3.34, 3.46)], color=C_TEAL_BD, lw=1.1, ms=8)
    ax.text(cx, 3.36, r"$\mathbf{h}_{2,\mathrm{raw}}$", ha="center", va="bottom", fontsize=7.1, color=C_TEAL_BD, fontweight="bold")

    # Residual (+) for h_L2 and h_state
    op_circle(ax, x0 + 1.24, 4.38, r"$\oplus$", r=0.17, fc=C_BLUE_BG, ec=C_BLUE_BD, fontsize=10)
    op_circle(ax, x0 + 3.34, 4.38, r"$\oplus$", r=0.17, fc=C_TEAL_BG, ec=C_TEAL_BD, fontsize=10)
    arrow(ax, (x0 + 1.24, 4.02), (x0 + 1.24, 4.21), color=C_BLUE_BD, lw=1.1, ms=8)
    arrow(ax, (x0 + 3.34, 4.02), (x0 + 3.34, 4.21), color=C_TEAL_BD, lw=1.1, ms=8)
    # Skip h_L1 line along left margin into both (+)
    poly_arrow(ax, [(x0 + 0.25, 1.04), (x0 + 0.12, 1.04), (x0 + 0.12, 4.38), (x0 + 1.07, 4.38)],
               color=C_BLUE_BD, lw=0.95, ls="--", ms=7)
    poly_arrow(ax, [(x0 + 0.12, 4.38), (x0 + 0.12, 4.78), (x0 + 2.80, 4.78), (x0 + 2.80, 4.38), (x0 + 3.17, 4.38)],
               color=C_BLUE_BD, lw=0.90, ls="--", ms=7)
    ax.text(x0 + 0.62, 4.53, r"$\mathbf{h}_{L1}$ skip", ha="center", va="center", fontsize=6.4, color=C_BLUE_BD)
    ax.text(x0 + 1.66, 4.62, r"$\mathbf{h}_{L2}$", ha="left", va="center", fontsize=7.6, color=C_BLUE_BD, fontweight="bold")
    ax.text(x0 + 3.74, 4.62, r"$\mathbf{h}_{\mathrm{state}}$", ha="left", va="center", fontsize=7.6, color=C_TEAL_BD, fontweight="bold")

    # Shared Exact Cayley Orthogonal Rotation Q
    rbox(ax, x0 + 0.35, 5.04, 3.88, 0.72,
         "Exact Cayley Orthogonal Subspace Rotation\n"
         r"$\mathbf{Q} = (I - \frac{1}{2}A)^{-1}(I + \frac{1}{2}A),\ \ A = R - R^\top$",
         fc="#FEF9C3", ec=C_AMBER_BD, lw=1.1, fontsize=7.3, fontweight="bold")
    arrow(ax, (x0 + 1.24, 4.55), (x0 + 1.24, 5.04), color=C_BLUE_BD, lw=1.1, ms=8)
    arrow(ax, (x0 + 3.34, 4.55), (x0 + 3.34, 5.04), color=C_TEAL_BD, lw=1.1, ms=8)

    # Split outputs: z_fast (80) & z_slow_pure (48)
    rbox(ax, x0 + 0.32, 6.24, 1.84, 0.56,
         r"$\mathbf{z}_{\mathrm{fast}}\!\in\!\mathbb{R}^{80}$" "\n(CI Local Dynamics)",
         fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.05, fontsize=7.3, fontweight="bold")
    rbox(ax, x0 + 2.42, 6.24, 1.84, 0.56,
         r"$\mathbf{z}_{\mathrm{slow}}^{\mathrm{pure}}\!\in\!\mathbb{R}^{48}$" "\n(Stat-Free Macro)",
         fc=C_AMBER_BG, ec=C_AMBER_BD, lw=1.1, fontsize=7.3, fontweight="bold")
    badge(ax, x0 + 4.16, 6.80, "v2.1", fontsize=6.0)
    arrow(ax, (x0 + 1.24, 5.76), (x0 + 1.24, 6.24), color=C_BLUE_BD, lw=1.15, ms=8)
    arrow(ax, (x0 + 3.34, 5.76), (x0 + 3.34, 6.24), color=C_AMBER_BD, lw=1.15, ms=8)

    # =========================================================================
    # PANEL (c): Multi-Slot PMA & v2.1 Zero-Init State Feedback (x0 = 10.16)
    # =========================================================================
    x0 = xs[2]
    cx = x0 + panel_w / 2.0

    # Bottom input z_slow_pure
    rbox(ax, x0 + 1.12, 0.80, 2.34, 0.48,
         r"Stat-Free $\mathbf{z}_{\mathrm{slow}}^{\mathrm{pure}}$ ($d_{\mathrm{slow}}\!=\!48$)",
         fc=C_AMBER_BG, ec=C_AMBER_BD, lw=1.05, fontsize=7.5, fontweight="bold")

    # Right branch: + Stat Emb (25% drop) -> PMA -> S_L3_slots + Ortho Gram
    rbox(ax, x0 + 2.38, 1.66, 1.98, 0.62,
         r"$+$ Stat Emb $(\mu, \log\sigma)$" "\n(25% Random Drop)",
         fc=C_TEAL_LT, ec=C_TEAL_BD, lw=0.95, fontsize=6.8)
    poly_arrow(ax, [(cx + 0.55, 1.28), (cx + 0.55, 1.46), (x0 + 3.37, 1.46), (x0 + 3.37, 1.66)],
               color=C_TEAL_BD, lw=1.1, ms=8)

    # Shared Multi-Slot Attentive PMA box spanning both branches (clean!)
    rbox(ax, x0 + 0.28, 2.66, 4.02, 0.94, fc=C_TEAL_BG, ec=C_TEAL_BD, lw=1.1, r=0.10, zorder=2)
    ax.text(cx, 3.42, r"Multi-Slot Attentive PMA  ($M_s = 4$ Learnable Queries)",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color=C_TEAL_BD, zorder=4)
    ax.text(cx, 3.04, r"Cross-Attn($\mathbf{Q}_{\mathrm{slot}},\,\mathbf{K}\!=\!\mathbf{V}\!=\!\mathrm{Visible\ Ch.}$)  $\to$  4 Competitive Slots",
            ha="center", va="center", fontsize=6.7, color=C_INK, zorder=4)
    # Left pure arrow straight up to PMA, right stat arrow up to PMA
    poly_arrow(ax, [(cx - 0.55, 1.28), (cx - 0.55, 1.46), (x0 + 1.22, 1.46), (x0 + 1.22, 2.66)],
               color=C_AMBER_BD, lw=1.15, ms=8)
    ax.text(x0 + 0.68, 2.02, "Stat-Free\nPure Path", ha="center", va="center", fontsize=6.6, color=C_AMBER_BD, fontweight="bold")
    arrow(ax, (x0 + 3.37, 2.28), (x0 + 3.37, 2.66), color=C_TEAL_BD, lw=1.1, ms=8)

    # Outputs of PMA: Left S_L3_pure -> Affinity -> LN -> Proj -> tanh(g_fb=0) -> (+) h_L2 -> h_out
    # Right: S_L3_slots + Ortho Gram Matrix visual
    rbox(ax, x0 + 2.48, 3.96, 1.86, 1.46, fc="#FFFFFF", ec=C_TEAL_BD, lw=1.0, r=0.10, zorder=2)
    ax.text(x0 + 3.41, 5.24, r"$\mathbf{S}_{L3}^{\mathrm{slots}}$ & $\mathcal{L}_{\mathrm{ortho}}$",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_TEAL_BD, zorder=4)
    # 4x4 Identity Gram matrix visual
    gx, gy, gsz = x0 + 3.03, 4.34, 0.19
    for rr in range(4):
        for cc in range(4):
            fc_g = "#10B981" if rr == cc else "#F1F5F9"
            ax.add_patch(Rectangle((gx + cc * gsz, gy + (3 - rr) * gsz), gsz - 0.02, gsz - 0.02,
                                   fc=fc_g, ec="#94A3B8", lw=0.5, zorder=4))
    ax.text(x0 + 3.41, 4.13, r"$\|\hat{S}\hat{S}^\top - I_4\|_F^2$",
            ha="center", va="center", fontsize=7.0, color=C_INK, zorder=4)
    arrow(ax, (x0 + 3.37, 3.60), (x0 + 3.37, 3.96), color=C_TEAL_BD, lw=1.1, ms=8)

    # Left: v2.1 Zero-Init Stat-Free Feedback stack
    rbox(ax, x0 + 0.28, 3.96, 1.96, 0.62,
         r"Slot Affinity Softmax" "\n" r"$\mathrm{softmax}(\mathbf{z}_{\mathrm{slow}}^{\mathrm{pure}}\mathbf{S}_{\mathrm{pure}}^\top/\!\sqrt{d})$",
         fc=C_AMBER_LT, ec=C_AMBER_BD, lw=1.0, fontsize=6.4)
    rbox(ax, x0 + 0.28, 4.86, 1.96, 0.56,
         r"$\mathrm{LN} \to \mathrm{Linear} \to \otimes\,\tanh(g_{\mathrm{fb}}\!=\!0)$",
         fc=C_AMBER_BG, ec=C_AMBER_BD, lw=1.1, fontsize=6.6, fontweight="bold")
    badge(ax, x0 + 2.16, 5.42, "v2.1", fontsize=6.0)
    arrow(ax, (x0 + 1.22, 3.60), (x0 + 1.22, 3.96), color=C_AMBER_BD, lw=1.1, ms=8)
    arrow(ax, (x0 + 1.22, 4.58), (x0 + 1.22, 4.86), color=C_AMBER_BD, lw=1.1, ms=8)

    # (+) with h_L2 -> h_out
    op_circle(ax, x0 + 1.26, 5.84, r"$\oplus$", r=0.17, fc=C_AMBER_BG, ec=C_AMBER_BD, fontsize=10)
    arrow(ax, (x0 + 1.26, 5.42), (x0 + 1.26, 5.67), color=C_AMBER_BD, lw=1.1, ms=8)
    rbox(ax, x0 + 2.48, 5.64, 1.86, 0.42, r"CI-Safe $\mathbf{h}_{L2}$",
         fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.0, fontsize=7.4, fontweight="bold")
    arrow(ax, (x0 + 2.48, 5.84), (x0 + 1.43, 5.84), color=C_BLUE_BD, lw=1.1, ms=8)

    rbox(ax, x0 + 0.42, 6.32, 3.74, 0.50,
         r"Forecasting Readout  $\mathbf{h}_{\mathrm{out}} = \mathbf{h}_{L2} + \tanh(g_{\mathrm{fb}})\,\mathrm{Proj}(\mathbf{c}_{\mathrm{pure}})$",
         fc=C_BLUE_LT, ec=C_BLUE_BD, lw=1.1, fontsize=6.6, fontweight="bold")
    poly_arrow(ax, [(x0 + 1.26, 6.01), (x0 + 1.26, 6.32)], color=C_INK, lw=1.15, ms=8)

    # =========================================================================
    # PANEL (d): Wide-Band Koopman Delta-t AdaLN Predictor & Loss (x0 = 15.12)
    # =========================================================================
    x0 = xs[3]
    cx = x0 + panel_w / 2.0

    # Bottom inputs: S_L3 (slow) + z_fast (fast)
    rbox(ax, x0 + 0.26, 0.80, 1.88, 0.48, r"Slot-Bound $\mathbf{S}_{L3}$",
         fc=C_TEAL_BG, ec=C_TEAL_BD, lw=1.0, fontsize=7.4, fontweight="bold")
    rbox(ax, x0 + 2.42, 0.80, 1.90, 0.48, r"Fallback $\mathbf{z}_{\mathrm{fast}}$",
         fc=C_BLUE_BG, ec=C_BLUE_BD, lw=1.0, fontsize=7.4, fontweight="bold")

    # Wide-Band Structured Koopman Operator (with mini damped rotation spiral!)
    rbox(ax, x0 + 0.26, 1.62, 4.06, 1.26, fc=C_AMBER_LT, ec=C_AMBER_BD, lw=1.15, r=0.10, zorder=2)
    badge(ax, x0 + 4.18, 2.86, "v2.1", fontsize=6.0)
    ax.text(x0 + 1.68, 2.66, "Wide-Band Structured Koopman",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=C_AMBER_BD, zorder=4)
    ax.text(x0 + 1.68, 2.24,
            r"Slow: Identity ($\mathbf{z}_{\mathrm{slow}}$)" "\n"
            r"Fast: $e^{-\sigma_k|\Delta t|}\mathbf{R}(\omega_k\Delta t)\,\mathbf{z}_{\mathrm{fast}}^{(k)}$" "\n"
            r"$\omega_k \in \mathrm{logspace}(0.05,\ \pi)$",
            ha="center", va="center", fontsize=6.8, color=C_INK, zorder=4, linespacing=1.28)
    # Mini damped phase-plane spiral on right side of box
    th = np.linspace(0, 4.2 * np.pi, 140)
    rad_s = 0.40 * np.exp(-0.14 * th)
    scx, scy = x0 + 3.62, 2.20
    ax.plot(scx + rad_s * np.cos(th), scy + rad_s * np.sin(th), color=C_AMBER_BD, lw=1.25, zorder=4)
    ax.scatter([scx + 0.40], [scy], s=14, color=C_BLUE_BD, zorder=5)
    ax.scatter([scx], [scy], s=14, color=C_ROSE_BD, zorder=5)
    ax.text(scx, 1.72, "Damped 2D Osc.", ha="center", va="center", fontsize=6.1, color=C_MUTED, zorder=4)

    arrow(ax, (x0 + 1.20, 1.28), (x0 + 1.20, 1.62), color=C_TEAL_BD, lw=1.1, ms=8)
    arrow(ax, (x0 + 3.37, 1.28), (x0 + 3.37, 1.62), color=C_BLUE_BD, lw=1.1, ms=8)

    # Delta-t AdaLN Cross-Attention Block (Q, K, V + exp(-gamma |dt|) + AdaLN-Zero)
    rbox(ax, x0 + 0.26, 3.24, 4.06, 1.48, fc="#FFFFFF", ec=C_ROSE_BD, lw=1.1, r=0.10, zorder=2)
    ax.text(cx, 4.54, r"$\Delta t$-AdaLN Cross-Attention Block  (Perm.-Equiv.)",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=C_ROSE_BD, zorder=4)
    rbox(ax, x0 + 0.44, 3.38, 3.70, 0.46,
         r"Cross-Attn ($\mathbf{Q},\mathbf{K},\mathbf{V}$) $-$ $|\Delta t|\cdot\mathrm{softplus}(\gamma_{\mathrm{space}})$",
         fc=C_ROSE_LT, ec=C_ROSE_BD, lw=0.85, fontsize=6.6)
    rbox(ax, x0 + 0.44, 3.96, 1.72, 0.40, r"AdaLN-Zero($\Delta t$)", fc=C_PURPLE_LT, ec=C_PURPLE_BD, lw=0.85, fontsize=6.7)
    rbox(ax, x0 + 2.42, 3.96, 1.72, 0.40, r"Residual $\oplus$ + FFN", fc=C_BLUE_LT, ec=C_BLUE_BD, lw=0.85, fontsize=6.7)
    arrow(ax, (x0 + 2.16, 4.16), (x0 + 2.42, 4.16), lw=0.95, ms=7)
    arrow(ax, (x0 + 1.30, 3.84), (x0 + 1.30, 3.96), lw=0.95, ms=7)

    arrow(ax, (cx, 2.88), (cx, 3.24), color=C_ROSE_BD, lw=1.15, ms=8)

    # Multi-Depth Latent Prediction Heads
    rbox(ax, x0 + 0.26, 5.06, 4.06, 0.62,
         "Multi-Depth Latent Heads (Zero Pixel Decoder)\n"
         r"$\widehat{\mathbf{tok}}\ \ \mid\ \ \hat{\mathbf{h}}_{L1}\ \ \mid\ \ \hat{\mathbf{z}}_{\mathrm{latent}}\ \ \mid\ \ \hat{\mathbf{z}}_{\mathrm{ctx}}$",
         fc=C_ROSE_BG, ec=C_ROSE_BD, lw=1.05, fontsize=7.2, fontweight="bold")
    arrow(ax, (cx, 4.72), (cx, 5.06), color=C_ROSE_BD, lw=1.15, ms=8)

    # 5-Term Pure-JEPA Loss
    rbox(ax, x0 + 0.26, 6.02, 4.06, 0.86,
         r"$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{pred}} + \mathcal{L}_{\mathrm{ctx}} + \mathcal{L}_{\mathrm{slot}} + \lambda_o\mathcal{L}_{\mathrm{ortho}}$"
         "\n"
         r"$+\ \lambda_s\mathcal{L}_{\mathrm{SIGReg}}^{\mathrm{cal}} + 0.1\,\mathcal{L}_{\mathrm{disp}}^{\mathrm{pure}}$",
         fc=C_AMBER_LT, ec=C_ROSE_BD, lw=1.2, fontsize=7.4, fontweight="bold", linespacing=1.35)
    badge(ax, x0 + 4.18, 6.86, "v2.1", fontsize=6.0)
    arrow(ax, (cx, 5.68), (cx, 6.02), color=C_ROSE_BD, lw=1.2, ms=9)

    plt.tight_layout(pad=0.2)
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    ideas_dir = Path("/home/fzg/My_Projects/JEPA/Pre-Train-JEPA/Ideas")
    art_dir = Path("/home/fzg/.gemini/antigravity/brain/f427e456-4cf8-4e50-bb92-c1b977eb4d29")

    fig1_outs = [
        ideas_dir / "dynastate_jepa_v2_1_fig1_overview.png",
        ideas_dir / "dynastate_jepa_v2_1_fig1_overview.pdf",
        ideas_dir / "dynastate_jepa_v2_1_fig1_overview.svg",
        art_dir / "dynastate_jepa_v2_1_fig1_overview.png",
    ]
    fig2_outs = [
        ideas_dir / "dynastate_jepa_v2_1_fig2_modules.png",
        ideas_dir / "dynastate_jepa_v2_1_fig2_modules.pdf",
        ideas_dir / "dynastate_jepa_v2_1_fig2_modules.svg",
        art_dir / "dynastate_jepa_v2_1_fig2_modules.png",
    ]
    draw_fig1_overview(fig1_outs)
    draw_fig2_modules(fig2_outs)
    print("Generated Fig 1 & Fig 2 (PNG/PDF/SVG) successfully.")


if __name__ == "__main__":
    main()
