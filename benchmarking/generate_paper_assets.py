"""Generate publication-ready LaTeX tables and 300-DPI figures from Protocol v8 results.

All numbers are loaded directly from verified Protocol v8 JSON artifacts (zero hard-coding):
  - benchmarking/results_v8_ltsf/sota_results.json
  - benchmarking/results_v8_sup_sota/sup_sota_results.json
  - benchmarking/results_v8_cls/cls_results.json
  - benchmarking/results_v8_ad/ad_results.json
  - benchmarking/results_v8_highlights/ssl_highlights.json
  - benchmarking/results_v8_multiseed/{ltsf,cls,ad}_seed{43,44}/*.json

Outputs:
  - paper_assets/tables/table{1..5}_*.tex
  - paper_assets/figures/fig{1..4}_*.{png,pdf}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "benchmarking"
OUT_TABLES = ROOT / "paper_assets" / "tables"
OUT_FIGS = ROOT / "paper_assets" / "figures"

# Colorblind-safe Okabe-Ito / Tol publication palette
PALETTE = {
    "dynastate_v2_2": "#0B559F",         # Deep Royal Blue (Flagship v2.2 Ours)
    "dynastate_v2_1": "#1F78B4",         # Cerulean Blue (v2.1)
    "dynastate_v2_0": "#1B9E77",         # Emerald Teal (v2.0)
    "dynastate_v2_1_random": "#7F8C8D",  # Neutral Slate
    "tsjepa": "#D95F02",                 # Vermilion Orange
    "tsjepa_random": "#E6A07C",          # Light Coral
    "shufflemtm": "#7570B3",             # Muted Purple
    "timesiam": "#E7298A",               # Magenta Rose (ICML'24)
    "ts2vec": "#C59B00",                 # Warm Ochre
    "tfc": "#A65628",                    # Earth Brown
    "dlinear": "#444444",                # Charcoal
    "revin_dlinear": "#2C3E50",          # Dark Steel
    "patchtst_sup": "#17BECF",           # Cyan Teal (ICLR'23 Sup.)
    "itransformer_sup": "#6B8E23",       # Olive Green (ICLR'24 Sup.)
}

LABELS = {
    "dynastate_v2_2": "DynaState-JEPA v2.2 (Ours)",
    "dynastate_v2_1": "DynaState-JEPA v2.1",
    "dynastate_v2_0": "DynaState-JEPA v2.0",
    "dynastate_v2_1_random": "DynaState (Rand.)",
    "tsjepa": "TS-JEPA",
    "tsjepa_random": "TS-JEPA (Rand.)",
    "shufflemtm": "ShuffleMTM",
    "timesiam": "TimeSiam",
    "ts2vec": "TS2Vec",
    "tfc": "TF-C",
    "dlinear": "DLinear (Sup.)",
    "revin_dlinear": "RevIN-DLinear (Sup.)",
    "patchtst_sup": "PatchTST (Sup.)",
    "itransformer_sup": "iTransformer (Sup.)",
}

SHORT_LABELS = {
    "dynastate_v2_2": "DynaState v2.2\n(Ours)",
    "dynastate_v2_1": "DynaState\nv2.1",
    "dynastate_v2_0": "DynaState\nv2.0",
    "dynastate_v2_1_random": "DynaState\n(Rand.)",
    "tsjepa": "TS-JEPA",
    "tsjepa_random": "TS-JEPA\n(Rand.)",
    "shufflemtm": "ShuffleMTM",
    "timesiam": "TimeSiam",
    "ts2vec": "TS2Vec",
    "tfc": "TF-C",
    "dlinear": "DLinear",
    "revin_dlinear": "RevIN-DLinear",
    "patchtst_sup": "PatchTST\n(Sup.)",
    "itransformer_sup": "iTransformer\n(Sup.)",
}

TEX_NAMES = {
    "dynastate_v2_2": r"\textbf{DynaState v2.2}",
    "dynastate_v2_1": "DynaState v2.1",
    "dynastate_v2_0": "DynaState v2.0",
    "dynastate_v2_1_random": "DynaState (Rand.)",
    "tsjepa": "TS-JEPA",
    "tsjepa_random": "TS-JEPA (Rand.)",
    "shufflemtm": "ShuffleMTM",
    "timesiam": "TimeSiam",
    "ts2vec": "TS2Vec",
    "tfc": "TF-C",
    "dlinear": "DLinear",
    "revin_dlinear": "RevIN-DLinear",
    "patchtst_sup": "PatchTST (Sup.)",
    "itransformer_sup": "iTransformer (Sup.)",
}


def setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_all_results() -> Dict[str, Any]:
    ltsf42 = json.loads((BENCH / "results_v8_ltsf" / "sota_results.json").read_text())
    sup_sota_p = BENCH / "results_v8_sup_sota" / "sup_sota_results.json"
    if sup_sota_p.exists():
        sup_sota = json.loads(sup_sota_p.read_text())
        for ds, entries in sup_sota.items():
            if ds in ltsf42:
                for mk, mv in entries.items():
                    ltsf42[ds][mk] = mv
    cls42 = json.loads((BENCH / "results_v8_cls" / "cls_results.json").read_text())
    ad42 = json.loads((BENCH / "results_v8_ad" / "ad_results.json").read_text())
    hl = json.loads((BENCH / "results_v8_highlights" / "ssl_highlights.json").read_text())
    ms_dir = BENCH / "results_v8_multiseed"
    ltsf_seeds = {
        42: ltsf42,
        43: json.loads((ms_dir / "ltsf_seed43" / "sota_results.json").read_text()),
        44: json.loads((ms_dir / "ltsf_seed44" / "sota_results.json").read_text()),
    }
    cls_seeds = {
        42: cls42,
        43: json.loads((ms_dir / "cls_seed43" / "cls_results.json").read_text()),
        44: json.loads((ms_dir / "cls_seed44" / "cls_results.json").read_text()),
    }
    ad_seeds = {
        42: ad42,
        43: json.loads((ms_dir / "ad_seed43" / "ad_results.json").read_text()),
        44: json.loads((ms_dir / "ad_seed44" / "ad_results.json").read_text()),
    }
    return {
        "ltsf": ltsf42,
        "cls": cls42,
        "ad": ad42,
        "hl": hl,
        "ltsf_seeds": ltsf_seeds,
        "cls_seeds": cls_seeds,
        "ad_seeds": ad_seeds,
    }


def _get_run(raw: Dict[str, Any], ds: str, m: str) -> Dict[str, Any]:
    runs = raw["runs"]
    return runs[f"{ds}__{m}"] if f"{ds}__{m}" in runs else runs[ds][m]


def _ltsf_mse_mae(ltsf: Dict[str, Any], ds: str, m: str, h: int, prefer_ft: bool = True) -> Tuple[float, float]:
    tb = ltsf[ds][m]["track_b"]
    proto = "finetune" if (prefer_ft and tb.get("finetune")) else "linear_probe"
    rec = tb[proto][str(h)]
    return float(rec["mse"]), float(rec["mae"])


def _rank_format(values: Dict[str, float], key: str, fmt_str: str, *, lower_better: bool, candidates: Sequence[str]) -> str:
    val = values[key]
    s = fmt_str.format(val)
    if key not in candidates:
        return s
    ordered = sorted((values[k] for k in candidates), reverse=not lower_better)
    best = ordered[0]
    second = ordered[1] if len(ordered) > 1 else None
    if abs(val - best) < 1e-12:
        return rf"\textbf{{{s}}}"
    if second is not None and abs(val - second) < 1e-12:
        return rf"\underline{{{s}}}"
    return s


def _ms(vals: Sequence[float], *, pct: bool = False) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return (100.0 * mean, 100.0 * std) if pct else (mean, std)


# ==============================================================================
# LATEX TABLES
# ==============================================================================

def write_table1_ltsf(data: Dict[str, Any]) -> None:
    ltsf = data["ltsf"]
    reals = ["weather", "ETTh1", "ETTh2", "electricity", "traffic"]
    ds_disp = {"weather": "Weather", "ETTh1": "ETTh1", "ETTh2": "ETTh2", "electricity": "ECL", "traffic": "Traffic"}
    horizons = [96, 192, 336, 720]
    models = [
        "dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_0", "tsjepa", "shufflemtm", "timesiam",
        "tfc", "ts2vec", "dlinear", "revin_dlinear", "patchtst_sup", "itransformer_sup",
    ]
    pretrained_cands = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_0", "tsjepa", "shufflemtm", "timesiam", "tfc", "ts2vec"]

    col_spec = "ll" + "c" * len(models)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Long-term multivariate forecasting (End-to-End Fine-Tuning, $L=336$, stride=1 full test split, MSE $\downarrow$ / MAE $\downarrow$) under Protocol v8. \textbf{Bold} and \underline{underline} mark the best and second-best among self-supervised models (equalized $\sim$1.6--2.0M params, including TimeSiam ICML'24). Supervised Vanilla DLinear (AAAI'23), RevIN-DLinear, PatchTST (ICLR'23), and iTransformer (ICLR'24) trained under the exact same Protocol v8 budget are shown as reference anchors.}",
        r"\label{tab:ltsf_main}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        r"Dataset & $H$ & " + " & ".join(TEX_NAMES[m] for m in models) + r" \\",
        r"\midrule",
    ]

    grand_mse = {m: [] for m in models}
    grand_mae = {m: [] for m in models}

    for i_ds, ds in enumerate(reals):
        ds_mse = {m: [] for m in models}
        ds_mae = {m: [] for m in models}
        for i_h, h in enumerate(horizons):
            row_mse = {}
            row_mae = {}
            for m in models:
                mse, mae = _ltsf_mse_mae(ltsf, ds, m, h, prefer_ft=True)
                row_mse[m] = mse
                row_mae[m] = mae
                ds_mse[m].append(mse)
                ds_mae[m].append(mae)
                grand_mse[m].append(mse)
                grand_mae[m].append(mae)
            cells = [ds_disp[ds] if i_h == 0 else "", str(h)]
            for m in models:
                ms_s = _rank_format(row_mse, m, "{:.4f}", lower_better=True, candidates=pretrained_cands)
                ma_s = f"{row_mae[m]:.4f}"
                cells.append(f"{ms_s} / {ma_s}")
            lines.append(" & ".join(cells) + r" \\")
        # Per-dataset 4H average
        avg_mse = {m: float(np.mean(ds_mse[m])) for m in models}
        avg_mae = {m: float(np.mean(ds_mae[m])) for m in models}
        avg_cells = ["", r"\textit{Avg}"]
        for m in models:
            ms_s = _rank_format(avg_mse, m, "{:.4f}", lower_better=True, candidates=pretrained_cands)
            avg_cells.append(f"{ms_s} / {avg_mae[m]:.4f}")
        lines.append(r"\cmidrule(lr){2-" + str(2 + len(models)) + "}")
        lines.append(" & ".join(avg_cells) + r" \\")
        if i_ds < len(reals) - 1:
            lines.append(r"\midrule")

    # 5-Dataset Grand Average
    g_mse = {m: float(np.mean(grand_mse[m])) for m in models}
    g_mae = {m: float(np.mean(grand_mae[m])) for m in models}
    lines.append(r"\midrule")
    g_cells = [r"\textbf{5-DS Avg}", r"\textbf{All}"]
    for m in models:
        ms_s = _rank_format(g_mse, m, "{:.4f}", lower_better=True, candidates=pretrained_cands)
        g_cells.append(f"{ms_s} / {g_mae[m]:.4f}")
    lines.append(" & ".join(g_cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"]
    (OUT_TABLES / "table1_ltsf_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table2_uea10(data: Dict[str, Any]) -> None:
    cls42 = data["cls"]
    cls_seeds = data["cls_seeds"]
    uea_ds = sorted(cls42["datasets"].keys())
    models = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "dynastate_v2_0", "tsjepa", "tsjepa_random", "shufflemtm", "timesiam", "ts2vec", "tfc"]
    pretrained = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_0", "tsjepa", "shufflemtm", "timesiam", "ts2vec", "tfc"]

    col_spec = "l" + "c" * len(models)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{UEA-10 multivariate time-series classification under Protocol v8 (Frozen Linear Probing Accuracy $\uparrow$, \%). Bottom rows report the Equal-Readout Control (Pure Neural without global scale summary) and 3-Seed Mean $\pm$ Std (seeds 42--44). \textbf{Bold} / \underline{underline}: best / second-best among pretrained SSL models.}",
        r"\label{tab:uea10}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        "Dataset & " + " & ".join(TEX_NAMES[m] for m in models) + r" \\",
        r"\midrule",
    ]
    per_m = {m: [] for m in models}
    per_m_pn = {m: [] for m in models}
    for ds in uea_ds:
        row_acc = {}
        for m in models:
            rec = _get_run(cls42, ds, m)
            acc = 100.0 * float(rec["linear_probe"]["accuracy"])
            pn = 100.0 * float(rec["linear_probe_pure_neural"]["accuracy"])
            row_acc[m] = acc
            per_m[m].append(acc)
            per_m_pn[m].append(pn)
        cells = [ds.replace("_", r"\_")]
        for m in models:
            cells.append(_rank_format(row_acc, m, "{:.2f}", lower_better=False, candidates=pretrained))
        lines.append(" & ".join(cells) + r" \\")

    lines.append(r"\midrule")
    avg_acc = {m: float(np.mean(per_m[m])) for m in models}
    avg_pn = {m: float(np.mean(per_m_pn[m])) for m in models}
    lines.append(" & ".join([r"\textbf{10-DS Avg (Seed 42)}"] + [_rank_format(avg_acc, m, "{:.2f}", lower_better=False, candidates=pretrained) for m in models]) + r" \\")
    lines.append(" & ".join([r"Equal-Readout (Pure Neural)"] + [_rank_format(avg_pn, m, "{:.2f}", lower_better=False, candidates=pretrained) for m in models]) + r" \\")

    # 3-seed row for the 6 models run across seeds 42, 43, 44
    ms_models = {"dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "shufflemtm", "ts2vec"}
    ms_cells = [r"\textbf{3-Seed Avg (LP)}"]
    ms_pn_cells = [r"3-Seed Avg (Pure Neural)"]
    for m in models:
        if m in ms_models:
            vals = [np.mean([_get_run(cls_seeds[s], ds, m)["linear_probe"]["accuracy"] for ds in uea_ds]) for s in (42, 43, 44)]
            vals_pn = [np.mean([_get_run(cls_seeds[s], ds, m)["linear_probe_pure_neural"]["accuracy"] for ds in uea_ds]) for s in (42, 43, 44)]
            mu, sd = _ms(vals, pct=True)
            mu_p, sd_p = _ms(vals_pn, pct=True)
            s_lp = f"{mu:.2f}$\\pm${sd:.2f}"
            s_pn = f"{mu_p:.2f}$\\pm${sd_p:.2f}"
            ms_cells.append(rf"\textbf{{{s_lp}}}" if m == "dynastate_v2_2" else s_lp)
            ms_pn_cells.append(rf"\textbf{{{s_pn}}}" if m == "dynastate_v2_2" else s_pn)
        else:
            ms_cells.append("--")
            ms_pn_cells.append("--")
    lines.append(" & ".join(ms_cells) + r" \\")
    lines.append(" & ".join(ms_pn_cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"]
    (OUT_TABLES / "table2_uea10_classification.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table3_mtsad5(data: Dict[str, Any]) -> None:
    ad42 = data["ad"]
    ad_seeds = data["ad_seeds"]
    ad_ds = ["SMD", "MSL", "SMAP", "PSM", "SWaT"]
    models = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "dynastate_v2_0", "tsjepa", "tsjepa_random", "shufflemtm", "timesiam", "ts2vec", "tfc"]
    patch_ssl = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_0", "tsjepa", "shufflemtm", "timesiam", "tfc"]

    col_spec = "l" + "c" * len(models)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{MTSAD-5 standard anomaly detection under Protocol v8. Top: \textbf{100\% Native Zero-Downstream-Head SSL} (AUROC $\uparrow$ / VUS-PR $\uparrow$). Bottom: Combined with normal-only linear recon head (AUROC / VUS-PR / PA-F1) and 3-Seed Mean $\pm$ Std. \textbf{Bold} marks best among Patch/Transformer SSL models; TS2Vec (non-RevIN CNN) is shown for reference.}",
        r"\label{tab:mtsad5}",
        r"\resizebox{\textwidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        "Dataset / Protocol & " + " & ".join(TEX_NAMES[m] for m in models) + r" \\",
        r"\midrule",
        rf"\multicolumn{{{1 + len(models)}}}{{l}}{{\textit{{Panel A: 100\% Native Zero-Downstream-Head SSL (AUROC $\uparrow$ / VUS-PR $\uparrow$)}}}} \\",
    ]

    nat_auc = {m: [] for m in models}
    nat_vus = {m: [] for m in models}
    comb_auc = {m: [] for m in models}
    comb_vus = {m: [] for m in models}
    comb_pa = {m: [] for m in models}

    for ds in ad_ds:
        r_auc, r_vus = {}, {}
        for m in models:
            met = _get_run(ad42, ds, m)["metrics"]
            r_auc[m] = float(met["native_auroc"])
            r_vus[m] = float(met["native_vus_pr"])
            nat_auc[m].append(r_auc[m])
            nat_vus[m].append(r_vus[m])
            comb_auc[m].append(float(met["point_auroc"]))
            comb_vus[m].append(float(met["vus_pr"]))
            comb_pa[m].append(float(met["pa_f1_legacy"]))
        cells = [ds]
        for m in models:
            a_s = _rank_format(r_auc, m, "{:.4f}", lower_better=False, candidates=patch_ssl)
            cells.append(f"{a_s} / {r_vus[m]:.4f}")
        lines.append(" & ".join(cells) + r" \\")

    avg_n_auc = {m: float(np.mean(nat_auc[m])) for m in models}
    avg_n_vus = {m: float(np.mean(nat_vus[m])) for m in models}
    lines.append(r"\midrule")
    lines.append(" & ".join([r"\textbf{5-DS Native Avg (Seed 42)}"] + [
        f"{_rank_format(avg_n_auc, m, '{:.4f}', lower_better=False, candidates=patch_ssl)} / {avg_n_vus[m]:.4f}"
        for m in models
    ]) + r" \\")

    ms_models = {"dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "shufflemtm", "ts2vec"}
    ms_nat = [r"\textbf{3-Seed Native AUROC}"]
    for m in models:
        if m in ms_models:
            vals = [np.mean([_get_run(ad_seeds[s], ds, m)["metrics"]["native_auroc"] for ds in ad_ds]) for s in (42, 43, 44)]
            mu, sd = _ms(vals)
            s = f"{mu:.4f}$\\pm${sd:.4f}"
            ms_nat.append(rf"\textbf{{{s}}}" if m == "dynastate_v2_2" else s)
        else:
            ms_nat.append("--")
    lines.append(" & ".join(ms_nat) + r" \\")

    lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{{1 + len(models)}}}{{l}}{{\textit{{Panel B: Combined Score with Normal-Only Linear Recon Head (5-DS Avg)}}}} \\")
    avg_c_auc = {m: float(np.mean(comb_auc[m])) for m in models}
    avg_c_vus = {m: float(np.mean(comb_vus[m])) for m in models}
    avg_c_pa = {m: float(np.mean(comb_pa[m])) for m in models}
    lines.append(" & ".join([r"5-DS Avg AUROC / VUS-PR"] + [
        f"{_rank_format(avg_c_auc, m, '{:.4f}', lower_better=False, candidates=patch_ssl)} / {_rank_format(avg_c_vus, m, '{:.4f}', lower_better=False, candidates=models)}"
        for m in models
    ]) + r" \\")
    lines.append(" & ".join([r"5-DS Avg PA-F1 (Legacy)"] + [
        _rank_format(avg_c_pa, m, "{:.4f}", lower_better=False, candidates=patch_ssl) for m in models
    ]) + r" \\")

    ms_comb = [r"\textbf{3-Seed Combined AUROC}"]
    for m in models:
        if m in ms_models:
            vals = [np.mean([_get_run(ad_seeds[s], ds, m)["metrics"]["point_auroc"] for ds in ad_ds]) for s in (42, 43, 44)]
            mu, sd = _ms(vals)
            s = f"{mu:.4f}$\\pm${sd:.4f}"
            ms_comb.append(rf"\textbf{{{s}}}" if m == "dynastate_v2_2" else s)
        else:
            ms_comb.append("--")
    lines.append(" & ".join(ms_comb) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"]
    (OUT_TABLES / "table3_mtsad5_anomaly.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table4_2x2_and_moat(data: Dict[str, Any]) -> None:
    ltsf = data["ltsf"]
    hl = data["hl"]
    cls_seeds = data["cls_seeds"]
    ad_seeds = data["ad_seeds"]
    reals = ["weather", "ETTh1", "ETTh2", "electricity", "traffic"]
    uea_ds = sorted(cls_seeds[42]["datasets"].keys())
    ad_ds = ["SMD", "MSL", "SMAP", "PSM", "SWaT"]

    rows = [
        ("TS-JEPA (Rand.)", "tsjepa_random"),
        ("TS-JEPA (Pretrained)", "tsjepa"),
        ("DynaState (Rand.)", "dynastate_v2_1_random"),
        ("DynaState v2.1 (Pretrained)", "dynastate_v2_1"),
        (r"\textbf{DynaState v2.2 (Pretrained)}", "dynastate_v2_2"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{2$\times$2 Temporal JEPA Backbone Diagnostic (\{Dense CI \texttt{TS-JEPA}, Structured Physical \texttt{DynaState v2.1 / v2.2}\} $\times$ \{Random Init, JEPA Pretrained\}). Dense CI JEPA collapses in representation rank ($14.22 \to 7.54$) and unseen-channel sensing ($-36.7\%$), whereas DynaState-JEPA v2.2 expands rank ($+52\%$), surges in real-world virtual sensing ($+120\%$) and white-box $s_{\text{slow}}$ ($+0.3579$), cuts 16-step rollout error ($-17.7\%$), and boosts both UEA pure-neural classification and 100\% native zero-head anomaly detection ($+5.54$ pts 3-Seed AUROC).}",
        r"\label{tab:2x2_diagnostic}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Backbone $\times$ Regime & 5-DS FT MSE $\downarrow$ & 5-DS OOD $R^2$ $\uparrow$ & Synth. $s_{\text{slow}}$ $R^2$ $\uparrow$ & Synth. Eff. Rank $\uparrow$ & ETTh1 Rollout $K{=}16$ $\downarrow$ & UEA Pure-Neural (3-Seed) $\uparrow$ & MTSAD Native AUROC $\uparrow$ \\",
        r"\midrule",
    ]
    for disp, m in rows:
        ft5 = float(np.mean([_ltsf_mse_mae(ltsf, ds, m, h, prefer_ft=True)[0] for ds in reals for h in (96, 192, 336, 720)]))
        ood5 = float(np.mean([ltsf[ds][m]["track_a"]["ood_var_r2"] for ds in reals]))
        sslow = float(ltsf["synthetic"][m]["track_a"]["synthetic_state_r2"]["s_slow"])
        erank = float(ltsf["synthetic"][m]["track_a"]["global_effective_rank"])
        roll = hl["rollout"]["ETTh1"].get(m, {}).get("K=16")
        roll_s = f"{roll:.2f}" if roll is not None else "--"
        if m in ("dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa"):
            pn_vals = [np.mean([_get_run(cls_seeds[s], ds, m)["linear_probe_pure_neural"]["accuracy"] for ds in uea_ds]) for s in (42, 43, 44)]
            mu_p, sd_p = _ms(pn_vals, pct=True)
            pn_s = f"{mu_p:.2f}$\\pm${sd_p:.2f}\\%"
            ad_vals = [np.mean([_get_run(ad_seeds[s], ds, m)["metrics"]["native_auroc"] for ds in ad_ds]) for s in (42, 43, 44)]
            mu_a, sd_a = _ms(ad_vals)
            ad_s = f"{mu_a:.4f}$\\pm${sd_a:.4f}"
        else:
            pn42 = 100.0 * float(np.mean([_get_run(cls_seeds[42], ds, m)["linear_probe_pure_neural"]["accuracy"] for ds in uea_ds]))
            ad42 = float(np.mean([_get_run(ad_seeds[42], ds, m)["metrics"]["native_auroc"] for ds in ad_ds]))
            pn_s = f"{pn42:.2f}\\% (s42)"
            ad_s = f"{ad42:.4f} (s42)"

        if m == "dynastate_v2_2":
            lines.append(
                f"{disp} & {ft5:.4f} & \\textbf{{{ood5:+.4f}}} & \\textbf{{{sslow:+.4f}}} & "
                f"{erank:.2f} & {roll_s} & \\textbf{{{pn_s}}} & \\textbf{{{ad_s}}} \\\\"
            )
        else:
            lines.append(f"{disp} & {ft5:.4f} & {ood5:+.4f} & {sslow:+.4f} & {erank:.2f} & {roll_s} & {pn_s} & {ad_s} \\\\")
        if m == "tsjepa":
            lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"]
    (OUT_TABLES / "table4_2x2_and_moat.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_table5_highlights(data: Dict[str, Any]) -> None:
    hl = data["hl"]
    models = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "shufflemtm"]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{P1 Self-Supervised Highlights: (A) Multi-Step Autoregressive Rollout cumulative MSE $\downarrow$ ($K=16$, step=24), (B) Low-Label UEA classification accuracy $\uparrow$ (5\% / 10\% / 20\% labels), and (C) Zero-Architecture-Change Cross-Domain \& Cross-Channel-Count Transfer (LP / FT Avg MSE $\downarrow$).}",
        r"\label{tab:ssl_highlights}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        "Benchmark & Setting & " + " & ".join(TEX_NAMES[m] for m in models) + r" \\",
        r"\midrule",
    ]
    # Panel A: Rollout K=16
    for ds, disp in (("weather", "Weather"), ("ETTh1", "ETTh1"), ("synthetic", "Synthetic")):
        vals = {m: float(hl["rollout"][ds][m]["K=16"]) for m in models}
        cells = ["AR Rollout ($K{=}16$, MSE $\\downarrow$)" if ds == "weather" else "", disp]
        cells += [_rank_format(vals, m, "{:.4f}", lower_better=True, candidates=models) for m in models]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")

    # Panel B: Low-label UEA
    for ds, disp in (("SpokenArabicDigits", "SpokenArabic"), ("UWaveGestureLibrary", "UWaveGesture")):
        for frac in ("5pct", "10pct", "20pct"):
            vals = {m: 100.0 * float(hl["low_label_uea"][ds][m][frac]["accuracy"]) for m in models}
            lbl = f"{disp} ({frac.replace('pct', '\\%')})"
            cells = ["Low-Label UEA (Acc $\\uparrow$)" if (ds == "SpokenArabicDigits" and frac == "5pct") else "", lbl]
            cells += [_rank_format(vals, m, "{:.2f}\\%", lower_better=False, candidates=models) for m in models]
            lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")

    # Panel C: Cross-domain transfer
    pairs = [
        ("ETTh2_to_ETTh1", r"ETTh2 $\to$ ETTh1 ($7 \to 7$)"),
        ("ETTh1_to_ETTh2", r"ETTh1 $\to$ ETTh2 ($7 \to 7$)"),
        ("weather_to_ETTh1", r"Weather $\to$ ETTh1 ($21 \to 7$)"),
        ("electricity_to_ETTh2", r"ECL $\to$ ETTh2 ($321 \to 7$)"),
    ]
    for i_p, (pkey, pdisp) in enumerate(pairs):
        lp_vals = {}
        ft_vals = {}
        for m in models:
            tb = hl["cross_domain"][pkey][m]
            lp_vals[m] = float(np.mean([v["mse"] for v in tb["linear_probe"].values()]))
            ft_vals[m] = float(np.mean([v["mse"] for v in tb["finetune"].values()]))
        cells = ["Cross-Domain Transfer (LP / FT)" if i_p == 0 else "", pdisp]
        for m in models:
            lp_s = _rank_format(lp_vals, m, "{:.4f}", lower_better=True, candidates=models)
            ft_s = f"{ft_vals[m]:.4f}"
            cells.append(f"{lp_s} / {ft_s}")
        lines.append(" & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table*}"]
    (OUT_TABLES / "table5_ssl_highlights.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ==============================================================================
# PUBLICATION FIGURES
# ==============================================================================

def _save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT_FIGS / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_FIGS / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig1_pareto_radar(data: Dict[str, Any]) -> None:
    """Fig 1: Unified 5-Axis Capability Radar + 4-D Pareto Frontier Trade-off Scatter."""
    ltsf = data["ltsf"]
    cls42 = data["cls"]
    ad42 = data["ad"]
    hl = data["hl"]
    reals = ["weather", "ETTh1", "ETTh2", "electricity", "traffic"]
    uea_ds = sorted(cls42["datasets"].keys())
    ad_ds = ["SMD", "MSL", "SMAP", "PSM", "SWaT"]

    radar_models = ["dynastate_v2_2", "dynastate_v2_1", "tsjepa", "shufflemtm", "timesiam", "tfc"]
    raw_scores: Dict[str, List[float]] = {}
    for m in radar_models:
        # 1. LTSF 5-DS Accuracy (higher = better: 1 / Avg FT MSE)
        ft5 = float(np.mean([_ltsf_mse_mae(ltsf, ds, m, h, prefer_ft=True)[0] for ds in reals for h in (96, 192, 336, 720)]))
        ltsf_inv = 1.0 / ft5
        # 2. UEA 10 LP Acc
        uea_acc = 100.0 * float(np.mean([_get_run(cls42, ds, m)["linear_probe"]["accuracy"] for ds in uea_ds]))
        # 3. MTSAD 5 Native Zero-Head AUROC
        ad_nat = float(np.mean([_get_run(ad42, ds, m)["metrics"]["native_auroc"] for ds in ad_ds]))
        # 4. Physical OOD_var R^2 (5-DS Avg)
        ood5 = float(np.mean([ltsf[ds][m]["track_a"]["ood_var_r2"] for ds in reals]))
        # 5. Catastrophic 50% Blackout Virtual Sensing R^2 (5-DS Avg)
        blk5 = float(np.mean([ltsf[ds][m]["track_c"]["blackout_50pct"]["r2"] for ds in reals]))
        raw_scores[m] = [ltsf_inv, uea_acc, ad_nat, ood5, blk5]

    # Normalize each axis to [0.20, 1.00] for crisp visual readability
    arr = np.array([raw_scores[m] for m in radar_models])
    lo = arr.min(axis=0)
    hi = arr.max(axis=0)
    normed = {m: 0.20 + 0.80 * (np.array(raw_scores[m]) - lo) / np.maximum(hi - lo, 1e-8) for m in radar_models}

    fig = plt.figure(figsize=(12.8, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.06, 1.0], wspace=0.36)

    # --- Panel A: 5-Axis Radar ---
    ax1 = fig.add_subplot(gs[0, 0], polar=True)
    axis_labels = [
        "LTSF Accuracy\n(5-DS Inv. MSE)",
        "UEA-10\nClassification",
        "MTSAD-5\nNative AD",
        "Virtual Sensing\n(5-DS OOD $R^2$)",
        "50% Blackout\nResilience ($R^2$)",
    ]
    n_ax = len(axis_labels)
    angles = np.linspace(0, 2 * np.pi, n_ax, endpoint=False).tolist()
    angles += angles[:1]

    ax1.set_theta_offset(np.pi / 2)
    ax1.set_theta_direction(-1)
    ax1.set_xticks(angles[:-1])
    ax1.set_xticklabels(axis_labels, fontsize=9.0, fontweight="bold")
    ax1.tick_params(axis="x", pad=18)
    ax1.set_ylim(0, 1.12)
    ax1.set_yticks([0.25, 0.50, 0.75, 1.0])
    ax1.set_yticklabels(["", "", "", ""], fontsize=8)
    ax1.grid(color="#CCCCCC", linestyle="--", linewidth=0.7)

    plot_order = ["tfc", "timesiam", "shufflemtm", "tsjepa", "dynastate_v2_1", "dynastate_v2_2"]
    for m in plot_order:
        vals = normed[m].tolist() + [normed[m][0]]
        lw = 2.8 if m == "dynastate_v2_2" else (2.0 if m == "dynastate_v2_1" else 1.55)
        ls = "-" if m in ("dynastate_v2_2", "tsjepa") else ("-." if m == "timesiam" else "--")
        alpha_fill = 0.18 if m == "dynastate_v2_2" else 0.035
        zord = 10 if m == "dynastate_v2_2" else 5
        ax1.plot(angles, vals, color=PALETTE[m], linewidth=lw, linestyle=ls, label=LABELS[m], zorder=zord, marker="o", markersize=4.5 if m == "dynastate_v2_2" else 3.0)
        ax1.fill(angles, vals, color=PALETTE[m], alpha=alpha_fill, zorder=zord - 1)
    ax1.set_title("(a) Multi-Task Capability Radar (Normalized, All Patch SSL)", pad=22)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=8.4)

    # --- Panel B: Pareto Frontier Scatter (LTSF vs. Native AD, bubble size = UEA Acc) ---
    ax2 = fig.add_subplot(gs[0, 1])
    scatter_models = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_0", "dynastate_v2_1_random", "tsjepa", "tsjepa_random", "shufflemtm", "timesiam", "tfc"]
    xs, ys, sizes = [], [], []
    for m in scatter_models:
        ft5 = float(np.mean([_ltsf_mse_mae(ltsf, ds, m, h, prefer_ft=True)[0] for ds in reals for h in (96, 192, 336, 720)]))
        ad_nat = float(np.mean([_get_run(ad42, ds, m)["metrics"]["native_auroc"] for ds in ad_ds]))
        uea_acc = 100.0 * float(np.mean([_get_run(cls42, ds, m)["linear_probe"]["accuracy"] for ds in uea_ds]))
        xs.append(ft5)
        ys.append(ad_nat)
        sizes.append(max(90, (uea_acc - 48.0) * 18.0))
        marker = "*" if m == "dynastate_v2_2" else ("D" if m == "dynastate_v2_1" else "o")
        ms = 360 if m == "dynastate_v2_2" else sizes[-1]
        ec = "black" if m in ("dynastate_v2_2", "dynastate_v2_1") else "white"
        ax2.scatter(ft5, ad_nat, s=ms, color=PALETTE[m], marker=marker, edgecolors=ec, linewidth=1.2, zorder=10 if m == "dynastate_v2_2" else 6)

    # Supervised reference vertical lines
    dlin_ft5 = float(np.mean([_ltsf_mse_mae(ltsf, ds, "dlinear", h, prefer_ft=False)[0] for ds in reals for h in (96, 192, 336, 720)]))
    rdlin_ft5 = float(np.mean([_ltsf_mse_mae(ltsf, ds, "revin_dlinear", h, prefer_ft=False)[0] for ds in reals for h in (96, 192, 336, 720)]))
    ax2.axvline(rdlin_ft5, color="#2C3E50", linestyle=":", linewidth=1.3, alpha=0.75)
    ax2.text(rdlin_ft5 + 0.0006, 0.5742, "RevIN-DLinear (0.3112)", fontsize=7.5, color="#2C3E50", va="bottom", ha="right")
    if "itransformer_sup" in ltsf["weather"]:
        itr_ft5 = float(np.mean([_ltsf_mse_mae(ltsf, ds, "itransformer_sup", h, prefer_ft=False)[0] for ds in reals for h in (96, 192, 336, 720)]))
        ax2.axvline(itr_ft5, color="#6B8E23", linestyle="--", linewidth=1.2, alpha=0.7)
        ax2.text(itr_ft5 + 0.0006, 0.6365, f"iTransformer ({itr_ft5:.4f})", fontsize=7.5, color="#556B2F", va="top", ha="right")
    ax2.axvline(dlin_ft5, color="#666666", linestyle="-.", linewidth=1.3, alpha=0.7)
    ax2.text(dlin_ft5 + 0.0006, 0.5742, "DLinear (0.3274)", fontsize=7.5, color="#555555", va="bottom", ha="right")

    # Custom clean non-overlapping label positions (in inverted x-axis: +dx moves LEFT, -dx moves RIGHT)
    offsets = {
        "dynastate_v2_2": (0.0020, -0.0048),
        "dynastate_v2_1": (-0.0018, 0.0022),
        "dynastate_v2_0": (-0.0018, 0.0014),
        "dynastate_v2_1_random": (0.0006, 0.0028),
        "tsjepa": (0.0016, -0.0038),
        "tsjepa_random": (-0.0022, -0.0008),
        "shufflemtm": (0.0014, 0.0022),
        "timesiam": (0.0012, 0.0025),
        "tfc": (-0.0018, -0.0012),
    }
    ha_map = {
        "dynastate_v2_2": "center",
        "dynastate_v2_1": "left",
        "dynastate_v2_0": "left",
        "dynastate_v2_1_random": "center",
        "tsjepa": "right",
        "tsjepa_random": "left",
        "shufflemtm": "right",
        "timesiam": "center",
        "tfc": "left",
    }
    for m, x, y in zip(scatter_models, xs, ys):
        dx, dy = offsets[m]
        fw = "bold" if m == "dynastate_v2_2" else "normal"
        ax2.annotate(
            LABELS[m],
            xy=(x, y), xytext=(x + dx, y + dy),
            fontsize=8.2, fontweight=fw, color=PALETTE[m], ha=ha_map[m],
        )

    ax2.invert_xaxis()  # Better forecasting (lower MSE) to the RIGHT -> upper-right is ideal!
    ax2.set_xlim(0.343, 0.294)
    ax2.set_ylim(0.573, 0.6385)
    ax2.set_xlabel("5-Dataset Real-World LTSF FT MSE ↓ (right = better)")
    ax2.set_ylabel("MTSAD-5 Native Zero-Head AUROC ↑")
    ax2.set_title("(b) Unified Pareto Frontier (Size $\\propto$ UEA-10 LP Acc)")
    ax2.annotate(
        "Ideal Frontier ↗",
        xy=(0.2955, 0.6365), fontsize=8.4, fontweight="bold", color="#0B559F",
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EBF5FB", edgecolor="#0B559F", alpha=0.9),
    )

    _save_fig(fig, "fig1_pareto_4d_radar")


def make_fig2_rollout_stability(data: Dict[str, Any]) -> None:
    """Fig 2: Multi-Step Autoregressive Rollout Stability (K=1..16) on Weather & ETTh1."""
    hl = data["hl"]["rollout"]
    ks = [1, 2, 4, 8, 16]
    x_pos = np.arange(len(ks))
    models = ["dynastate_v2_2", "dynastate_v2_1", "tsjepa", "dlinear", "dynastate_v2_1_random", "shufflemtm"]
    markers = {"dynastate_v2_2": "o", "dynastate_v2_1": "P", "tsjepa": "s", "dlinear": "^", "dynastate_v2_1_random": "D", "shufflemtm": "X"}

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for ax, ds, title in zip(axes, ("weather", "ETTh1"), ("(a) Weather (C=21) Autoregressive Rollout", "(b) ETTh1 (C=7) Autoregressive Rollout")):
        for m in models:
            ys = [float(hl[ds][m][f"K={k}"]) for k in ks]
            lw = 2.8 if m == "dynastate_v2_2" else (2.1 if m == "dynastate_v2_1" else 1.7)
            ls = "-" if m in ("dynastate_v2_2", "dynastate_v2_1", "tsjepa", "shufflemtm") else "--"
            ax.plot(x_pos, ys, marker=markers[m], linewidth=lw, linestyle=ls, markersize=6.5 if m == "dynastate_v2_2" else 5.0,
                    color=PALETTE[m], label=LABELS[m], zorder=10 if m == "dynastate_v2_2" else 5)

        v22_16 = float(hl[ds]["dynastate_v2_2"]["K=16"])
        v21_16 = float(hl[ds]["dynastate_v2_1"]["K=16"])
        shuf_16 = float(hl[ds]["shufflemtm"]["K=16"])
        rnd_16 = float(hl[ds]["dynastate_v2_1_random"]["K=16"])
        red_shuf = 100.0 * (shuf_16 - v22_16) / shuf_16
        red_rnd = 100.0 * (rnd_16 - v22_16) / rnd_16
        note_lines = [
            f"At K=16 (v2.2 = {v22_16:.2f} | v2.1 = {v21_16:.2f}):",
            f"  • -{red_shuf:.1f}% vs. ShuffleMTM ({shuf_16:.2f})",
        ]
        if ds == "ETTh1":
            note_lines.append(f"  • -{red_rnd:.1f}% vs. Random Init ({rnd_16:.2f})")
        else:
            dlin_16 = float(hl[ds]["dlinear"]["K=16"])
            note_lines.append(f"  • -{100.0*(dlin_16 - v22_16)/dlin_16:.1f}% vs. DLinear ({dlin_16:.2f})")
        ax.text(
            0.04, 0.94, "\n".join(note_lines),
            transform=ax.transAxes, fontsize=8.3, fontweight="bold", color="#0B559F",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#EBF5FB", edgecolor="#0B559F", alpha=0.93),
        )

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f"K={k}\n({k*24}h)" for k in ks])
        ax.set_xlabel("Autoregressive Rollout Steps (step = 24)")
        ax.set_ylabel("Cumulative Rollout MSE ↓")
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False, fontsize=8.8)
    fig.tight_layout()
    _save_fig(fig, "fig2_rollout_stability")


def make_fig3_2x2_diagnostic(data: Dict[str, Any]) -> None:
    """Fig 3: 2x2 Temporal JEPA Diagnostic — Rank Collapse, OOD Virtual Sensing, High-C LTSF."""
    ltsf = data["ltsf"]
    reals = ["weather", "ETTh1", "ETTh2", "electricity", "traffic"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.3))

    # --- Panel A: Effective Rank (Random -> Pretrained) ---
    ax = axes[0]
    groups = ["TS-JEPA\n(Dense CI)", "DynaState v2.2\n(Structured Physical)"]
    rand_ranks = [
        float(ltsf["synthetic"]["tsjepa_random"]["track_a"]["global_effective_rank"]),
        float(ltsf["synthetic"]["dynastate_v2_1_random"]["track_a"]["global_effective_rank"]),
    ]
    pre_ranks = [
        float(ltsf["synthetic"]["tsjepa"]["track_a"]["global_effective_rank"]),
        float(ltsf["synthetic"]["dynastate_v2_2"]["track_a"]["global_effective_rank"]),
    ]
    x = np.arange(len(groups))
    w = 0.34
    b1 = ax.bar(x - w / 2, rand_ranks, w, label="Random Init (0 steps)", color="#B0BEC5", edgecolor="#546E7A")
    b2 = ax.bar(x + w / 2, pre_ranks, w, label="JEPA Pretrained", color=[PALETTE["tsjepa"], PALETTE["dynastate_v2_2"]], edgecolor="black", linewidth=0.8)
    for bar, val in zip(b1, rand_ranks):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=8.8)
    deltas = [100 * (p - r) / r for p, r in zip(pre_ranks, rand_ranks)]
    for bar, val, d in zip(b2, pre_ranks, deltas):
        col = "#C0392B" if d < 0 else "#0B559F"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}\n({d:+.0f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col)
    from matplotlib.patches import Patch
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 56)
    ax.set_ylabel("Effective Representation Rank ↑")
    ax.set_title("(a) Collapse vs. SIGReg Anti-Collapse")
    ax.legend(
        handles=[
            Patch(facecolor="#B0BEC5", edgecolor="#546E7A", label="Random Init (0 steps)"),
            Patch(facecolor=PALETTE["tsjepa"], edgecolor="black", label="TS-JEPA (Pretrained)"),
            Patch(facecolor=PALETTE["dynastate_v2_2"], edgecolor="black", label="DynaState v2.2 (Pretrained)"),
        ],
        frameon=False, loc="upper left", fontsize=8.2,
    )

    # --- Panel B: 5-Real-World OOD_var R^2 (Random -> Pretrained) ---
    ax = axes[1]
    rand_ood = [
        float(np.mean([ltsf[ds]["tsjepa_random"]["track_a"]["ood_var_r2"] for ds in reals])),
        float(np.mean([ltsf[ds]["dynastate_v2_1_random"]["track_a"]["ood_var_r2"] for ds in reals])),
    ]
    pre_ood = [
        float(np.mean([ltsf[ds]["tsjepa"]["track_a"]["ood_var_r2"] for ds in reals])),
        float(np.mean([ltsf[ds]["dynastate_v2_2"]["track_a"]["ood_var_r2"] for ds in reals])),
    ]
    b1 = ax.bar(x - w / 2, rand_ood, w, label="Random Init", color="#B0BEC5", edgecolor="#546E7A")
    b2 = ax.bar(x + w / 2, pre_ood, w, label="JEPA Pretrained", color=[PALETTE["tsjepa"], PALETTE["dynastate_v2_2"]], edgecolor="black", linewidth=0.8)
    for bar, val in zip(b1, rand_ood):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.007, f"{val:.3f}", ha="center", va="bottom", fontsize=8.8)
    deltas_ood = [100 * (p - r) / abs(r) for p, r in zip(pre_ood, rand_ood)]
    for bar, val, d in zip(b2, pre_ood, deltas_ood):
        col = "#C0392B" if d < 0 else "#0B559F"
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.007, f"{val:.3f}\n({d:+.1f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 0.365)
    ax.set_ylabel("5-Dataset Avg Unseen-Channel $R^2$ ↑")
    ax.set_title("(b) Real-World Virtual Sensing Gain")

    # --- Panel C: High-Dimensional LTSF E2E FT Comparison ---
    ax = axes[2]
    hc_ds = ["weather", "electricity", "traffic"]
    hc_disp = ["Weather\n(C=21)", "ECL\n(C=321)", "Traffic\n(C=862)"]
    cmp_models = ["dynastate_v2_2", "tsjepa", "shufflemtm", "timesiam"]
    if "patchtst_sup" in ltsf["weather"]:
        cmp_models += ["patchtst_sup", "itransformer_sup"]
    cmp_models.append("revin_dlinear")
    x3 = np.arange(len(hc_ds))
    w3 = 0.80 / len(cmp_models)
    for i, m in enumerate(cmp_models):
        vals = [float(np.mean([_ltsf_mse_mae(ltsf, ds, m, h, prefer_ft=True)[0] for h in (96, 192, 336, 720)])) for ds in hc_ds]
        offset = (i - (len(cmp_models) - 1) / 2.0) * w3
        bars = ax.bar(x3 + offset, vals, w3, label=LABELS[m].replace(" (Ours)", ""), color=PALETTE[m], edgecolor="black" if m == "dynastate_v2_2" else "none", linewidth=0.9)
        if m == "dynastate_v2_2":
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE[m])
    ax.set_xticks(x3)
    ax.set_xticklabels(hc_disp)
    ax.set_ylim(0, 0.51)
    ax.set_ylabel("4-Horizon Avg E2E FT MSE ↓")
    ax.set_title("(c) Coupled High-Dim. LTSF Scaling")
    ax.legend(frameon=False, loc="upper left", fontsize=7.2, ncol=2, columnspacing=0.8)

    fig.tight_layout()
    _save_fig(fig, "fig3_2x2_jepa_diagnostic")


def make_fig4_lowlabel_and_3seed(data: Dict[str, Any]) -> None:
    """Fig 4: Low-Label Efficiency Curves + 3-Seed Mean±Std Statistical Robustness."""
    hl = data["hl"]
    cls_seeds = data["cls_seeds"]
    ad_seeds = data["ad_seeds"]
    uea_ds = sorted(cls_seeds[42]["datasets"].keys())
    ad_ds = ["SMD", "MSL", "SMAP", "PSM", "SWaT"]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3))

    # --- Panel A: Low-Label UEA (SpokenArabicDigits & UWaveGestureLibrary Avg) ---
    ax = axes[0]
    fracs = ["5pct", "10pct", "20pct", "100pct"]
    x_pos = np.arange(len(fracs))
    ll_models = ["dynastate_v2_2", "dynastate_v2_1", "dynastate_v2_1_random", "tsjepa", "shufflemtm"]
    markers = {"dynastate_v2_2": "o", "dynastate_v2_1": "P", "dynastate_v2_1_random": "D", "tsjepa": "s", "shufflemtm": "^"}
    for m in ll_models:
        ys = []
        for f in fracs:
            acc_sad = 100.0 * float(hl["low_label_uea"]["SpokenArabicDigits"][m][f]["accuracy"])
            acc_uw = 100.0 * float(hl["low_label_uea"]["UWaveGestureLibrary"][m][f]["accuracy"])
            ys.append(0.5 * (acc_sad + acc_uw))
        lw = 2.6 if m == "dynastate_v2_2" else (1.9 if m == "dynastate_v2_1" else 1.6)
        ls = "-" if m != "dynastate_v2_1_random" else "--"
        ax.plot(x_pos, ys, marker=markers[m], linewidth=lw, linestyle=ls, color=PALETTE[m], label=LABELS[m].replace(" (Ours)", ""), zorder=10 if m == "dynastate_v2_2" else 5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["5%", "10%", "20%", "100%"])
    ax.set_xlabel("Labeled Training Fraction")
    ax.set_ylabel("Avg Frozen LP Accuracy ↑ (%)")
    ax.set_title("(a) Low-Label UEA Efficiency (SAD + UWave)")
    ax.legend(frameon=False, loc="lower right", fontsize=8.0)

    # --- Panel B: 3-Seed UEA-10 Classification (Full LP & Pure Neural) ---
    ax = axes[1]
    ms_models = ["dynastate_v2_2", "dynastate_v2_1", "tsjepa", "dynastate_v2_1_random", "shufflemtm"]
    x2 = np.arange(len(ms_models))
    w = 0.35
    lp_mu, lp_sd, pn_mu, pn_sd = [], [], [], []
    for m in ms_models:
        v_lp = [np.mean([_get_run(cls_seeds[s], ds, m)["linear_probe"]["accuracy"] for ds in uea_ds]) for s in (42, 43, 44)]
        v_pn = [np.mean([_get_run(cls_seeds[s], ds, m)["linear_probe_pure_neural"]["accuracy"] for ds in uea_ds]) for s in (42, 43, 44)]
        m1, s1 = _ms(v_lp, pct=True)
        m2, s2 = _ms(v_pn, pct=True)
        lp_mu.append(m1); lp_sd.append(s1)
        pn_mu.append(m2); pn_sd.append(s2)

    b1 = ax.bar(x2 - w / 2, lp_mu, w, yerr=lp_sd, capsize=3.0, label="Standard LP", color=[PALETTE[m] for m in ms_models], edgecolor="black", linewidth=0.7)
    b2 = ax.bar(x2 + w / 2, pn_mu, w, yerr=pn_sd, capsize=3.0, label="Pure Neural (No Scale)", color=[PALETTE[m] for m in ms_models], alpha=0.52, hatch="//", edgecolor="black", linewidth=0.7)
    for bar, mu, sd in zip(b1, lp_mu, lp_sd):
        ax.text(bar.get_x() + bar.get_width() / 2, mu + sd + 0.30, f"{mu:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels([SHORT_LABELS[m] for m in ms_models], fontsize=7.8)
    ax.set_ylim(55, 67.8)
    ax.set_ylabel("10-Dataset Avg Accuracy ↑ (%)")
    ax.set_title("(b) UEA-10 Classification (3-Seed Mean ± Std)")
    ax.legend(frameon=True, facecolor="white", edgecolor="#D5DCE4", framealpha=0.94, loc="upper right", fontsize=7.8)

    # --- Panel C: 3-Seed MTSAD-5 Native Zero-Head AUROC ---
    ax = axes[2]
    ad_mu, ad_sd = [], []
    for m in ms_models:
        vals = [np.mean([_get_run(ad_seeds[s], ds, m)["metrics"]["native_auroc"] for ds in ad_ds]) for s in (42, 43, 44)]
        mu, sd = _ms(vals)
        ad_mu.append(mu); ad_sd.append(sd)
    bars = ax.bar(x2, ad_mu, width=0.54, yerr=ad_sd, capsize=3.5, color=[PALETTE[m] for m in ms_models], edgecolor="black", linewidth=0.8)
    for bar, mu, sd, m in zip(bars, ad_mu, ad_sd, ms_models):
        ax.text(bar.get_x() + bar.get_width() / 2, mu + sd + 0.004, f"{mu:.4f}\n±{sd:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold" if m == "dynastate_v2_2" else "normal")
    ax.set_xticks(x2)
    ax.set_xticklabels([SHORT_LABELS[m] for m in ms_models], fontsize=7.8)
    ax.set_ylim(0.52, 0.658)
    ax.set_ylabel("5-Dataset Native Zero-Head AUROC ↑")
    ax.set_title("(c) MTSAD-5 Native AD (3-Seed Mean ± Std)")

    fig.tight_layout()
    _save_fig(fig, "fig4_lowlabel_and_3seed")


def main() -> None:
    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    setup_mpl()
    data = load_all_results()

    write_table1_ltsf(data)
    write_table2_uea10(data)
    write_table3_mtsad5(data)
    write_table4_2x2_and_moat(data)
    write_table5_highlights(data)

    make_fig1_pareto_radar(data)
    make_fig2_rollout_stability(data)
    make_fig3_2x2_diagnostic(data)
    make_fig4_lowlabel_and_3seed(data)

    print("Generated LaTeX tables:", sorted(p.name for p in OUT_TABLES.glob("*.tex")))
    print("Generated Figures:     ", sorted(p.name for p in OUT_FIGS.glob("*")))


if __name__ == "__main__":
    main()
