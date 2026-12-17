# DynaState-JEPA v1.2

DynaState-JEPA learns multivariate time-series states from masked windows. The online encoder uses channel-independent RevIN, trend/seasonal decomposition, a multiscale TCN, and two temporal RoPE blocks. Two sparse lag-graph blocks mix routed channels before an orthogonal projection splits the representation into slow and fast subspaces. Multi-query attention pools slow states across channels per patch and across the full window.

## Install and run

```bash
cd /home/fzg/My_Projects/JEPA/Pre-Train-JEPA
PYTHON=/home/fzg/miniconda3/envs/pretrain/bin/python
"$PYTHON" -m pip install --no-build-isolation --no-deps -e .

/home/fzg/miniconda3/envs/pretrain/bin/pytest -q
"$PYTHON" scripts/run_mvp_ablations.py --suite v1_2 --quick --output-dir results_v1_2_quick
"$PYTHON" scripts/benchmark_scalability.py --quick --output-dir results_v1_2_quick
"$PYTHON" scripts/train_pretrain.py --config configs/weather_mvp.yaml --output results_v1_2/weather.pt
"$PYTHON" scripts/evaluate_downstream.py results_v1_2/weather.pt --track both --pred-len 96 --output results_v1_2/weather_h96.json
```

The v1.2 suite writes `ablation_results.json` and `summary.md` under `results_v1_2/` by default. Omit `--quick` for full training or use `--only` with an experiment name. The runner defaults to `--suite v1_1`, with the original model options and `results_v1_1/` as its default output. A quick trial uses two updates at batch size 4, up to 20 chronologically spread windows per evaluation split, and one downstream head epoch. Use `--epochs` to override pretraining epochs and `--pred-lens` to set comma-separated forecast horizons.

The synthetic, weather, and ETTh configs use 20 pretraining and 20 probe epochs, batch size 128, and 32 four-sample patches per window. The 321-channel electricity and 862-channel traffic configs use 10 pretraining and 12 probe epochs, 16 eight-sample patches, and eight neighbors. Device selection defaults to CUDA when available. CUDA training uses mixed precision and activation checkpointing and records peak allocated memory.

## Data and masking

- Window tensors use `[batch, time, channel]`. Channel tokens use `[batch, channel, patch, feature]`. Dense graph diagnostics use `[batch, patch, receiver, source]`.
- CSVs are read from the `datasets/` directory beside the repository or from `DYNASTATE_DATA_ROOT`. Time-sorted windows stay inside chronological 70/10/20 splits, with the standardizer fitted on training rows. Forecast scores use these train-standardized units. Training windows are globally shuffled unless `sequential_batch` is enabled. Adjacent sequential windows can overlap heavily.
- The synthetic benchmark has 12 sensors driven by an OU trend, a regime-dependent oscillator, and a fast AR process. Each active edge injects a known lagged source drive and two additional delayed taps. Dropout intervals remove incident graph edges and increase sensor noise. The item metadata contains the three latent trajectories, regime, adjacency, and raw-sample lags.
- The online encoder masks raw samples before normalization, tokenization, or frequency routing. Alpha masks hide one channel, beta masks hide a time block, and gamma masks hide a whole channel plus a time block and supervise their intersection. The EMA encoder receives the full input. Its targets are layer-normalized and sliced at supervised outputs.
- Slow predictions use coarse targets and preferred context four patches back. Fast predictions use individual targets and preferred context one patch back. The predictor uses eligible earlier patches when available and falls back to the nearest visible context at boundaries. SIGReg applies the batch-normalized Epps-Pulley statistic to one visible token per window after a BN projector. The loss weight ramps to `0.05` over the first epoch and gradients into the encoder are scaled by `0.25`. The reconstruction decoder sees predicted masked latents with reduced upstream gradients. Lag temperature, EMA momentum, and reconstruction weight follow the schedules in `experiment.py`.

## Experiments and diagnostics

- `exp3_v1_2_sigreg` sweeps fast-only SIGReg on synthetic and includes no SIGReg and all-subspace variants. It reports Graph AUC and latent-state recovery.
- `real_v1_2_core` compares CI Patch-JEPA and DynaState-JEPA on weather and ETTh1 at 24- and 96-sample horizons.
- `real_v1_2_high_c` makes the same comparison on electricity and traffic and reports the supervised DLinear forecast at both horizons.

Each epoch records subspace effective rank and participation ratio, the change in prediction L1 after permuting time gaps, within-window transition R@1, graph health, cross-layer linear CKA, a validation OOD-channel ridge score, and the LeJEPA proxy. Above 100 channels, the dashboard uses up to four validation windows and skips the dense graph. Causal routing uses raw and first-difference spectra from the visible prefix through the current patch. Lagged innovation correlation affects both the lag distribution and sparse edge weights. Synthetic diagnostics report graph AUC, lag MAE in raw samples, routed and active true-edge coverage, and lag-grid oracle MAE.

The scalability benchmark measures one forward and backward pass through a sparse DynaState lag-graph block or a matched-width dense channel-patch attention block with explicit pairwise lag bias. Exact frequency neighbor search does quadratic work in the channel count with bounded workspace. The full CUDA benchmark uses batch size 8 and all six channel counts, recording latency, peak allocated memory, and OOMs in `scalability.md` and `scalability.json`. The quick run uses batch size 1 at 12 and 21 channels on CPU or CUDA.

Track A compares an attentive head, a mean-pool head, and a state-only linear probe for synthetic latent recovery. The attentive and mean heads use train-standardized regression targets and also classify the regime. For OOD variable decoding, a fixed quarter of channels is masked in both probe splits. A ridge probe predicts their final values from the combined visible-channel final-patch and global states. Track B fits the same linear forecasting head on two frozen readouts (final-patch or time-mean encoder features, each with directly predicted future latents) and trains a separate supervised DLinear reference for each horizon. Probe and forecasting head test scores use the untouched chronological test split.
