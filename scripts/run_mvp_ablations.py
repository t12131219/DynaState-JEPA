#!/usr/bin/env python3
"""Run the falsification, architectural, collapse, and real-data comparisons."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dynastate_jepa.experiment import evaluate, load_config, save_json, setup_runtime, train


DYNASTATE = "dynastate_v1_1"
DYNASTATE_V1_2 = "dynastate_v1_2"
DYNASTATE_V1_3 = "dynastate_v1_3"
SUITES = {
    "v1_1": ("exp1_falsification", "exp2_constraints", "exp3_collapse", "real_data"),
    "v1_2": ("exp3_v1_2_sigreg", "real_v1_2_core", "real_v1_2_high_c"),
    "v1_3": ("v1_3_slot_scaling", "v1_3_synthetic"),
}
FORECAST_READOUTS = (("Last", "last_step_enc_pred_concat"), ("Mean", "time_mean_pool"),
                     ("DLinear", "dlinear"))


def trials():
    for name in ("mode1_naive", "mode2_naive", "vanilla_jepa", DYNASTATE):
        yield "exp1_falsification", "synthetic", name, name, {}, False
    ladder = (
        ("ci", "ci_patch_jepa", {}),
        ("frequency_route", DYNASTATE, dict(lag_window=0, use_delta=False, use_loo_mask=False,
                                            cross_channel_masks=False)),
        ("causal_sharp_lag", DYNASTATE, dict(use_delta=False, use_loo_mask=False,
                                              cross_channel_masks=False)),
        ("delta_and_loo", DYNASTATE, {}),
    )
    for data in ("synthetic", "weather", "etth2"):
        for name, variant, overrides in ladder:
            # Isolate architectural constraints in the entire ladder.
            overrides = dict(overrides, sigreg_scope="none", use_recon=False, use_subspace_binding=False)
            yield "exp2_constraints", data, name, variant, overrides, False
    for name, overrides in (
        ("none", dict(sigreg_scope="none", use_recon=False)),
        ("sig_0.001", dict(sig_weight=.001)),
        ("sig_0.003", dict(sig_weight=.003)),
        ("sig_0.01", dict(sig_weight=.01)),
        ("sig_0.05", dict(sig_weight=.05)),
        ("all_subspaces", dict(sigreg_scope="all", sig_weight=.05)),
        ("no_recon", dict(use_recon=False)),
        ("sequential_batch", {}),
    ):
        yield "exp3_collapse", "synthetic", name, DYNASTATE, overrides, name == "sequential_batch"
    for data in ("weather", "etth1", "etth2", "exchange"):
        for variant in ("ci_patch_jepa", DYNASTATE):
            yield "real_data", data, variant, variant, {}, False


def trials_v1_2():
    for name, overrides in (
        ("none", dict(sigreg_scope="none")),
        ("sig_0.01", dict(sig_weight=.01)),
        ("sig_0.05", dict(sig_weight=.05)),
        ("sig_0.2", dict(sig_weight=.2)),
        ("all_subspaces", dict(sigreg_scope="all", sig_weight=.05)),
    ):
        yield "exp3_v1_2_sigreg", "synthetic", name, DYNASTATE_V1_2, overrides, False
    for experiment, datasets in (("real_v1_2_core", ("weather", "etth1")),
                                 ("real_v1_2_high_c", ("electricity", "traffic"))):
        for data in datasets:
            for variant in ("ci_patch_jepa", DYNASTATE_V1_2):
                yield experiment, data, variant, variant, {}, False


def trials_v1_3():
    experiment = "v1_3_slot_scaling"
    for data, counts in (("traffic", (1, 8, 16)), ("electricity", (1, 8)), ("weather", (1, 4))):
        if data != "weather":
            yield experiment, data, "ci_patch_jepa", "ci_patch_jepa", dict(n_slots=1), False
        for slots in counts:
            yield experiment, data, f"slots_{slots}", DYNASTATE_V1_3, dict(n_slots=slots), False
    for slots in (1, 4):
        yield "v1_3_synthetic", "synthetic", f"slots_{slots}", DYNASTATE_V1_3, dict(n_slots=slots), False


def score_cell(value, precision=4):
    return "—" if value is None else f"{value:.{precision}f}"


def summary(path, results, quick, device, suite="v1_1"):
    horizons = sorted({24, 96} | {int(h) for row in results for h in row.get("track_b", {})})
    columns = ["Experiment", "Dataset", "Variant", "Val pred loss", "Transition R@1", "Lag MAE",
               "Graph AUC", "OOD_var R²", "Peak VRAM (MiB)", "State Ridge (s/o/f)"]
    show_slots = any("n_slots" in row["config"]["model"] for row in results)
    if show_slots:
        columns[3:3] = ["Slots", r"Slot Div (\|cos\|)", "Slow rank", "Fast rank"]
    columns.extend(f"H={h} {label} MSE" for h in horizons for label, _ in FORECAST_READOUTS)
    lines = [f"# DynaState-JEPA {suite.replace('_', '.')}", "",
             f"Run mode **{'quick' if quick else 'full'}** on **{device}**.", "",
             "| " + " | ".join(columns) + " |", "|---|---|---|" + "---:|" * (len(columns) - 3)]
    for row in results:
        final = row["history"][-1]
        diag = final["diagnostics"]
        forecast = row.get("track_b", {})
        scores = [final["val"]["pred_loss"], diag["transition_r_at_1"], diag.get("lag_mae"),
                  diag.get("graph_auc"), row["track_a"]["ood_var"]["r2"]]
        cells = [row["experiment"], row["dataset"], row["name"]]
        if show_slots:
            slots = row["config"]["model"].get("n_slots")
            cells.extend((str(slots) if slots is not None else "—",
                          score_cell(diag.get("slot_mean_abs_cos")),
                          score_cell(diag["z_slow"]["effective_rank"]),
                          score_cell(diag["z_fast"]["effective_rank"])))
        cells.extend(map(score_cell, scores))
        cells.append(score_cell(row["peak_cuda_allocated_mib"], precision=1))
        ridge = row["track_a"].get("state_ridge")
        cells.append(" / ".join(score_cell(ridge[key]) for key in ("s_slow", "s_osc", "s_fast"))
                     if ridge else "—")
        cells.extend(score_cell(forecast.get(str(h), {}).get(key, {}).get("mse"))
                     for h in horizons for _, key in FORECAST_READOUTS)
        lines.append("| " + " | ".join(cells) + " |")
    synthetic = [row for row in results if row["dataset"] == "synthetic"]
    if synthetic:
        lines.extend(["", "## Synthetic State Recovery", "",
                      "| Experiment | Variant | Slow R² | Oscillator R² | Fast R² | Regime accuracy | Slow rank | Fast rank |",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        for row in synthetic:
            state = row["track_a"]["attentive_probe"]
            diag = row["history"][-1]["diagnostics"]
            scores = [state[k] for k in ("s_slow", "s_osc", "s_fast", "regime_accuracy")]
            scores.extend(diag[k]["effective_rank"] for k in ("z_slow", "z_fast"))
            cells = [row["experiment"], row["name"], *(f"{value:.4f}" for value in scores)]
            lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def positive_int(text):
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_pred_lens(text):
    return tuple(dict.fromkeys(positive_int(item) for item in text.split(",")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--suite", choices=SUITES, default="v1_1")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--only", choices=tuple(name for suite in SUITES.values() for name in suite))
    parser.add_argument("--epochs", type=positive_int, help="override pretraining epochs, including in quick mode")
    parser.add_argument("--pred-lens", type=parse_pred_lens,
                        help="comma-separated forecast horizons (real data: 24,96; constraints: 24)")
    args = parser.parse_args()
    if args.only and args.only not in SUITES[args.suite]:
        parser.error(f"{args.only} is outside suite {args.suite}")
    output_dir = args.output_dir or ROOT / f"results_{args.suite}"
    device = setup_runtime(args.device)
    results = []
    memo = {}
    suite_trials = {"v1_1": trials, "v1_2": trials_v1_2, "v1_3": trials_v1_3}
    for experiment, data, name, variant, overrides, sequential in suite_trials[args.suite]():
        if args.only and args.only != experiment:
            continue
        config = load_config(ROOT / "configs" / f"{'etth2' if data == 'exchange' else data}_mvp.yaml")
        if data == "exchange":
            config["dataset"] = "exchange_rate.csv"
        config.update(variant=variant, sequential_batch=sequential)
        if args.suite != "v1_3":
            config["model"].pop("n_slots", None)
            config["model"]["legacy_pma"] = True
            if data in ("electricity", "traffic"):
                config.update(epochs=10, steps_per_epoch=120 if data == "traffic" else 150)
        if args.suite == "v1_1":
            config["model"].pop("sig_grad_scale", None)
            config["model"]["sig_weight"] = .003
        config["model"].update(overrides)
        if args.epochs is not None:
            config["epochs"] = args.epochs
        pred_lens = ()
        if data != "synthetic":
            both_horizons = experiment.startswith("real_") or experiment == "v1_3_slot_scaling"
            pred_lens = args.pred_lens or ((24, 96) if both_horizons else (24,))
            config["pred_lens"] = list(pred_lens)
        print(f"{experiment} / {data} / {name}", flush=True)
        key = (data, variant, tuple(sorted(config["model"].items())), sequential, pred_lens)
        if key not in memo:
            model, report = train(config, device, args.quick, epochs=args.epochs)
            scores = evaluate(model, config, device, args.quick)
            if pred_lens:
                scores["track_b"] = {
                    str(h): evaluate(model, dict(config, pred_len=h), device, args.quick,
                                     state=False, forecast=True)["track_b"] for h in pred_lens}
            memo[key] = dict(**report, **scores)
            del model
        results.append(dict(experiment=experiment, dataset=config["dataset"], name=name, config=config,
                            **memo[key]))
        save_json(output_dir / "ablation_results.json",
                  dict(quick=args.quick, device=str(device), trials=results))
        summary(output_dir / "summary.md", results, args.quick, device, args.suite)


if __name__ == "__main__":
    main()
