# Code walkthrough

`TIDER.py` implements the ICLR model. `adaTIDER.py` adds adaptive seasonality and a learned cross-channel regularizer. Both files contain their own CLI, model and training loop. The AdaTIDER class retains the name `TIDER` inside its script.

## From input to score

1. The `__main__` block loads the input `X[N,T]`, makes training, validation and test copies, and applies artificial masks per row. `NaN` represents excluded or originally missing entries.
2. `one_snapshot` creates the model and Adam optimizer. `train` shuffles channel indices and groups them in batches. `forward` combines a batch of channel embeddings with the entire time axis.
3. `obsloss` and `obsLossF` compute mean squared error over non-NaN observations. The objective adds the enabled factor-norm, bias and trend penalties. AdaTIDER adds the graph penalty when its weight is positive.
4. Every epoch runs a validation pass with the same objective and no optimizer update, and saves a checkpoint when the objective improves.
5. `one_snapshot` reloads the selected state. `test` reconstructs the final `n_test` columns for all rows and extracts only non-NaN test targets and their predictions. `evaluated_message` turns the paired vectors into printed metrics.

The learned time embeddings are defined over the supplied time span. `infer` selects existing time indices from that span. Scoring just the final columns therefore remains an imputation task.

## Tensor shapes and model functions

The paper writes the time representation with time in columns. The code stores it with time in rows. With a batch of `B` channels, `S` requested time indices, latent dimension `D`, and time-bias dimension `D_b`, TIDER combines factors of shape `(B, D+D_b)` and `(S, D+D_b)` to produce `(B, S)` via `ms @ mt.T`. AdaTIDER appends `u_bias_dim` additional coordinates to both factors.

| Paper concept | Implementation |
| --- | --- |
| Channel representation | `getu` reads `s_embeddings`. A block of ones makes the time bias shared across channels. AdaTIDER adds a channel embedding that is paired with ones on the time side. |
| Trend | `getv_trend` reads `t_embeddings_trend` at requested time indices, yielding `(S,D)`. The paper constrains neighboring time positions. In the public TIDER script, `trend_loss` differences neighboring latent coordinates in the `(T,D)` embedding. AdaTIDER first transposes and then differences neighboring time steps. |
| Seasonality | `getv_season` returns `(S,D)`, summing sine and cosine basis functions times learned coefficient vectors in `t_embeddings_season`. TIDER uses a base period supplied as `seasonality`. Harmonic indices in the code start at zero, whereas paper Eq. 8 starts at one. |
| Local temporal bias | `bias_t` yields a vector at every time point. `bias_loss` aligns and transforms lagged slices with one linear map per lag. `arloss_bias` takes the norm of the residual. The released default lag list includes lag zero. |
| Weighted reconstruction | `getv` mixes trend and seasonality with two trainable softmax weights, appends time bias, then `_forward` multiplies the channel and time factors. |
| Spatial regularization | AdaTIDER's `spatialloss` forms an affinity from the current batch's channel-bias embeddings and uses a Laplacian penalty on the main embeddings. TIDER defines a separate `spatialloss` helper that is unused in its training loop. |

Both scripts' factor, bias and trend penalties use `torch.linalg.norm` as implemented. The ICLR paper presents squared-norm penalties. `update_obs` is defined in both files and is not used by the CLI path. AdaTIDER declares `F_ada`, while the active spatial loss is computed directly from `s_embeddings_bias`.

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
