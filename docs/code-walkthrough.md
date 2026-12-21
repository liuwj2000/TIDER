# Code walkthrough

`TIDER.py` implements the ICLR model. `adaTIDER.py` adds adaptive seasonality and a learned cross-channel regularizer. Both files contain their own CLI, model and training loop. The AdaTIDER class retains the name `TIDER` inside its script.

## From input to score

1. The `__main__` block loads the input `X[N,T]`, makes training, validation and test copies, and applies artificial masks per row. `NaN` represents excluded or originally missing entries.
2. `one_snapshot` creates the model and Adam optimizer. `train` shuffles channel indices and groups them in batches. `forward` combines a batch of channel embeddings with the entire time axis.
3. `obsloss` and `obsLossF` compute mean squared error over non-NaN observations. The objective adds the enabled factor-norm, bias and trend penalties. AdaTIDER adds the graph penalty when its weight is positive.
4. Every epoch runs a validation pass with the same objective and no optimizer update, and saves a checkpoint when the objective improves.
5. `one_snapshot` reloads the selected state. `test` reconstructs the final `n_test` columns for all rows and extracts only non-NaN test targets and their predictions. `evaluated_message` turns the paired vectors into printed metrics.

The learned time embeddings are defined over the supplied time span. `infer` selects existing time indices from that span. Scoring just the final columns therefore remains an imputation task.

## TIDER implementation

The model in [`TIDER.py`](../TIDER.py) stores one learned row per channel and one trend row and bias row per time index. For the requested channel and time indices it constructs these factors:

```text
channel factor = [channel_embedding | ones(D_b)]
time factor    = [alpha * trend + beta * seasonality | time_bias]
reconstruction = channel_factor @ time_factor.T
```

The code stores time along the first axis of the time factor. With `B` selected channels, `S` requested time indices, latent width `D` and time-bias width `D_b`, the factors have shapes `(B, D + D_b)` and `(S, D + D_b)`. The reconstruction has shape `(B, S)`. The ones block broadcasts the summed time bias across all selected channels. A two-element softmax yields the shared weights `alpha` and `beta`. For seasonality, the script evaluates sine and cosine waves at harmonics of the base period passed in `--seasonality` and learns their coefficient vectors.

TIDER fits these factors with Adam by minimizing mean squared error on the observed entries of the training copy. Enabled penalties apply to the factor norms, time-bias lag residuals and trend embeddings. [ICLR paper](https://openreview.net/forum?id=rdjeCNUS6TG)

## AdaTIDER implementation

The class in [`adaTIDER.py`](../adaTIDER.py) is also named `TIDER`. AdaTIDER estimates periods from the input with a real FFT, then learns the coefficients of their Fourier bases together with the channel, trend and bias embeddings.

```text
channel factor = [channel_embedding | ones(D_b) | channel_bias]
time factor    = [alpha * trend + beta * multi_period_seasonality | time_bias | ones(D_u)]
reconstruction = channel_factor @ time_factor.T
```

The extra `D_u` coordinates add a time-independent offset to each channel. During training, the channel-bias embeddings of the current batch also produce the affinity matrix used to regularize the main channel embeddings. AdaTIDER adds that graph penalty when `--lambda_spatial` is positive. The Fourier bases are cached for full-span training and rebuilt for inference on the final scoring window. [TKDE paper](https://doi.org/10.1109/TKDE.2025.3558405) · [AdaTIDER reproduction guide](adatider.md)

## Tensor shapes and model functions

The table covers each method and property of the `TIDER` class. In the code, `roads` denotes channel indices and `times` denotes time indices. [`TIDER.py`](../TIDER.py) · [`adaTIDER.py`](../adaTIDER.py)

| Method or property | Role in the released code |
| --- | --- |
| `__init__` | Allocates the channel, trend, Fourier coefficient and temporal-bias embeddings, the two mixture logits, and one bias projection per lag. AdaTIDER also allocates the channel-bias embedding and Fourier caches for full-span and final-window inference. |
| `_forward` | Calls `getu` and `getv` for the provided index arrays and multiplies their factors to return the reconstruction. AdaTIDER forwards `if_infer` to select the Fourier cache. |
| `forward` | Builds indices for the complete time axis and reconstructs every time column for the supplied channel batch. This is the path used by the observation loss. |
| `infer` | Builds indices for all channels and the final `n_step` time columns and calls `_forward`. Both scripts use the device configured by the CLI for the time indices. AdaTIDER also fills its final-window Fourier cache. |
| `bias_loss` | Aligns temporal-bias embeddings at each configured lag, sums their learned linear projections and subtracts the matching current bias vector. It returns the residual tensor for `arloss_bias`. Both default lag lists include lag zero. |
| `get_device` | Property that returns the device of the main channel embedding weights. |
| `getu` | Selects main channel embeddings and appends ones for the bias at each time point. AdaTIDER also appends the learned channel-bias embedding. |
| `getv` | Retrieves trend and seasonality, mixes them with the two softmax weights and appends temporal bias. AdaTIDER adds ones for the channel-bias product. |
| `getv_trend` | Looks up the trend embedding for each requested timestamp and returns a matrix of shape `(S, D)`. |
| `getv_season` | Multiplies the sine and cosine values by their learned coefficient vectors and sums the terms into a matrix of shape `(S, D)`. TIDER uses the supplied period. AdaTIDER sums over the estimated periods using the full-span or inference cache. |
| `calc_x_vec` | In `TIDER.py`, evaluates the sine and cosine for harmonic index `n` at the requested times using `2*pi*n/seasonal`. AdaTIDER computes these bases in `__init__` and `infer`. |

## Training and evaluation functions

| Function | Role in the released code |
| --- | --- |
| `get_top_freq` | AdaTIDER's FFT helper. It fills gaps for spectral analysis, ranks frequency bins and converts the selected bins to distinct integer periods. See [AdaTIDER period selection](#adatider-period-selection). |
| `obsloss` | Takes a channel batch from the input copy, moves it to the model's device, reconstructs the corresponding rows with `forward` and calls `obsLossF`. |
| `obsLossF` | Uses the non-NaN entries of the target copy to select paired targets and predictions, then computes their mean squared error. |
| `l2loss` | Evaluates both factors over all channels and times and adds their separately weighted `torch.linalg.norm` values. The CLI supplies `--eta` for both weights. |
| `arloss_bias` | Evaluates `bias_loss` over the full time axis and scales its residual norm by `--lambda_ar`. |
| `trend_loss` | Differences adjacent entries of the trend embedding and scales the norm by `--lambda_trend`. TIDER differences latent coordinates in the stored `(T, D)` tensor. AdaTIDER transposes first and differences time steps. |
| `spatialloss` | TIDER accepts a precomputed graph Laplacian for this helper. The TIDER CLI objective omits it. AdaTIDER computes a batch Laplacian from the channel-bias embeddings and applies it to the main channel embeddings. |
| `train.train_step` | Computes the observation loss and enabled regularizers for one batch. With the training flag set, it clears gradients, backpropagates and updates the parameters. |
| `train.train_epoch` | Shuffles channel indices, groups them into batches and returns the NaN-aware mean of the batch objectives. The validation pass uses the same batching helper with optimizer updates disabled. |
| `train` | Runs the configured number of epochs, evaluates the validation objective after each training pass and writes the best model state dictionary to `--save_path`. |
| `one_snapshot` | Creates the model and Adam optimizer, runs `train`, reinstantiates the model and loads the selected state dictionary. It prints the learned mixture weights and calls `test`. |
| `test` | Runs inference with gradients disabled, selects predictions and non-NaN test targets in the final scoring window and returns paired NumPy arrays. |
| `evaluated_message` | Formats RMSE and MAE over the evaluated pairs. It computes the maximum absolute error and `MAEP` on the subset with nonzero targets. The percentage-error term divides absolute error by the signed target and reports a fraction. |
| `update_obs` | Copies observed entries from its second input into the first input in place while skipping the final time column. The CLI training and test flow leaves this helper unused. |

The factor, trend and bias penalties use norms in the released scripts. The ICLR paper specifies corresponding squared-norm penalties and indexes the Fourier harmonics from one. The released scripts count harmonics from zero. AdaTIDER allocates an `F_ada` layer. The active graph penalty uses `s_embeddings_bias` directly. For reproducibility, both scripts parse arguments at module load, set their NumPy and PyTorch seeds and depend on CLI state for the checkpoint path.

## Mask details

For row `i`, denote its shuffled time indices by `p`, and let `a = int(T * valid)` and `b = int(T * (1 - drop_rate))`. For the usual setting `0 < a <= b < T`, the slices are:

| Copy | Indices retained before original NaNs are considered |
| --- | --- |
| Training | `p[a:b]` and `p[-1]` |
| Validation | `p[:a]` and `p[-1]` |
| Test | `p[b:]` |

The `[:-1]` slices in the two assignments keep the last shuffled index in all three copies. If that entry was originally observed, it can contribute both to training and validation, and to test when it falls inside the final scoring window. The paper describes disjoint held-out subsets. The table above describes what the public entry points execute. Use the paper protocol when designing a new disjoint benchmark and identify the implementation used when reporting any resulting metrics.

## AdaTIDER period selection

The [AdaTIDER reproduction guide](adatider.md#what-the-code-trains) maps the AdaTIDER-specific functions to the training workflow and documents the graph and period-coefficient computations.

`get_top_freq` drops all-missing rows for spectral analysis, fills NaNs in the remaining rows with the corresponding row mean, computes a real FFT over time, and averages magnitudes across channels. It suppresses the DC bin by setting its magnitude to zero. It selects high-magnitude bins, converts them to integer periods and deduplicates the periods. This runs on `x`, the input matrix before artificial masking. So artificially held-out observations can influence period selection. The original NaNs still participate as missing data in the training and test masks. The model uses these periods for cached sinusoidal bases and recomputes the bases for its final-window inference.
