# AdaTIDER reproduction guide

`adaTIDER.py` implements the AdaTIDER model from the 2025 TKDE paper. Start with the CPU example, then use the same entry point on a prepared dataset. The paper describes the model architecture in Section V and the experiment protocol in Section VI. [TKDE paper](https://doi.org/10.1109/TKDE.2025.3558405) · [Author's PDF](https://xiucheng.org/assets/pdfs/tkde25-adatider.pdf)

## Run a CPU example

Set up Python 3.12 and install PyTorch and the pinned dependencies using the [README](../readme.md#run-a-small-example-on-cpu). Run these commands from the repository root.

```sh
python examples/make_demo_data.py runs/demo.txt
python adaTIDER.py --datadir runs/demo.txt --device cpu --save_path runs/adatider-demo.pt --n_test 96 --num_epochs 5 --batch_size 6 --dim_size 10 --bias_dimension 2 --season_num 3 --topk_freq 2 --learning_rate 0.01
```

The script prints the input shape `(6, 96)`, periods 12 and 24 in time steps (in its internal order), the selected epoch, trend and seasonality weights, and the evaluation window length. Check for finite metrics and a checkpoint at `runs/adatider-demo.pt`. The five epochs exercise the training and evaluation path on synthetic data.

## Run on public data

For a complete dataset, use comma-separated `.txt` with channels in rows, ordered time steps in columns and `NaN` for missing values. The released `.npy` reader applies `[:100, :1000]` before splitting and estimating periods. Choose `--n_test` within `1..T`, using the length **after loading**. Set `--n_test T` to score the whole input span. Supply the explicit device `cpu` or a visible CUDA device such as `cuda:0`. The script defaults to `cuda:1`.

| Dataset in the TKDE paper | Full input shape | `--n_test` for full-span scoring | Preparation |
| --- | ---: | ---: | --- |
| Guangzhou | 214 × 500 | 500 | Convert the public Guangzhou tensor to `data/guangzhou.txt`. |
| Solar-Energy | 137 × 52,560 | 52560 | Convert the public Solar-Energy archive to `data/solar.txt`. |
| Westminster | 7,489 × 744 | 744 | Use the January 2020 Westminster matrix if available. |
| Westminster-Central | 284 × 4,273 | 4273 | Use the six-month Westminster subset for Table III if available. |

The paper reports that its Westminster data is no longer publicly accessible. The repository contains neither Westminster matrix nor the original segment selection for either matrix. Refer to the [shared data guide](data.md) for public source versions, missing-value handling and matrix layout. [TKDE paper, Sections VI-A and VI-B](https://xiucheng.org/assets/pdfs/tkde25-adatider.pdf#page=6)

```sh
python examples/prepare_public_data.py guangzhou path/to/tensor.mat data/guangzhou.txt
python examples/prepare_public_data.py solar path/to/solar_AL.txt.gz data/solar.txt
```

For a recorded Guangzhou run, set Python's shuffle seed before invoking the entry point. The script itself seeds NumPy and PyTorch. This example fits the complete Guangzhou matrix for 500 epochs and explicitly records the values used for the AdaTIDER-specific settings.

```sh
python -c "from pathlib import Path; Path('runs').mkdir(exist_ok=True)"
python -c "import random,runpy,sys; random.seed(int(sys.argv.pop(1))); script=sys.argv.pop(1); runpy.run_path(script,run_name='__main__')" 101 adaTIDER.py --datadir data/guangzhou.txt --device cpu --save_path runs/adatider-guangzhou-r02-seed101.pt --n_test 500 --num_epochs 500 --batch_size 32 --valid 0.1 --drop_rate 0.2 --dim_size 50 --bias_dimension 4 --u_bias_dim 4 --season_num 10 --topk_freq 3 --learning_rate 0.001 --eta 0.01 --lambda_trend 0.1 --lambda_ar 0.1 --lambda_spatial 0.01 --lag_list "[0,1,2,3,4,5]"
```

The command follows the paper's guidance to use a small number of candidate frequencies and `D = 50` on a simpler dataset. It uses 500 epochs for this recorded example. The script default is 5,000 epochs. [TKDE paper, Section VI-I](https://xiucheng.org/assets/pdfs/tkde25-adatider.pdf#page=10)

The example was verified on Windows with Python 3.12.14, PyTorch 2.5.1+cpu, `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`. The Guangzhou text input had shape `(214, 500)` and SHA-256 `3b70d6983b75f5f098cc02addc7614582bcd1ee026cf4d4ab09970f4123607c1`. The script detected periods `[125, 166, 71]` in time steps and selected epoch index 498. The single run produced RMSE 6.695, MAE 5.062 and `MAEP` 0.1844.

To evaluate a second missing rate, use `--drop_rate 0.4` and a distinct checkpoint path. For a new seven-run summary, repeat each setting with seven recorded Python shuffle seeds, such as 101 through 107, and average each metric across the seven runs. Record the input checksum, detected periods in printed order, full command, shuffle seed, package versions, device and stdout alongside each checkpoint.

## What the code trains

| Step | Code to read | Operation |
| --- | --- | --- |
| Prepare the inputs | `__main__`, `get_top_freq` | Load the matrix and create the same row-wise artificial masks used by TIDER. For period estimation, remove all-missing rows, mean-fill the remaining NaNs, run an FFT along time, and rank bins by mean magnitude across channels. The DC magnitude is set to zero. Convert selected bins `k` to integer periods `T/k` and remove duplicates. |
| Build time and channel factors | `TIDER.__init__`, `getu`, `getv`, `getv_season` | The class is named `TIDER` in the AdaTIDER script. Channel factors concatenate the main embedding, ones for the shared time bias and an additional channel-bias embedding. Time factors concatenate the softmax-weighted trend and multi-period seasonality, time bias and ones for the channel bias. For `B` channels and `S` time indices, the factor product gives a `B × S` reconstruction. |
| Fit and validate | `one_snapshot`, `train`, `obsLossF`, `spatialloss` | Train with Adam in channel batches spanning the full time axis. The objective comprises mean squared error over visible entries and the enabled factor norm, neighboring-time trend, lagged time-bias and graph penalties. `spatialloss` forms each batch's affinity from the channel-bias embeddings and applies the Laplacian penalty to the main embeddings. The checkpoint is selected by the regularized validation objective. |
| Reload and score | `test`, `infer`, `evaluated_message` | Reload the best state dictionary, reconstruct the last `n_test` columns and score their non-NaN test targets. Output includes RMSE and MAE, plus percentage error labeled `MAEP` as a fraction. The percentage error and maximum error omit zero targets. |

### AdaTIDER-specific parameters

| CLI argument | Default | Meaning |
| --- | ---: | --- |
| `--topk_freq` | 10 | Candidate FFT-bin count `Q`. The model uses the number of distinct integer periods returned by the FFT step. Start with 2 or 3 and check the printed periods. |
| `--season_num` | 10 | Harmonic indices per selected period. The code counts from zero to `K - 1`. |
| `--dim_size` | 50 | Dimension `D` shared by the main embeddings and the trend and seasonality representations. |
| `--bias_dimension` | 4 | Temporal-bias dimension `D_T`. |
| `--u_bias_dim` | 4 | Channel-bias dimension `D_U`. |
| `--lambda_spatial` | 0.01 | Batch graph penalty weight. Setting it to zero disables the penalty and keeps the channel bias in the reconstruction. |

See the [full CLI reference](reproduction.md#command-line-arguments) for the remaining options. For short or nearly constant data, use a candidate count below the real-FFT bin count and ensure enough nonzero spectral peaks. This avoids selecting the DC bin and attempting to divide by zero. The model checkpoint stores trainable weights. The input shape, model arguments and detected period order are needed to reconstruct the Fourier bases when reloading outside the CLI.

## Scope of experiment reproduction

The TKDE paper reports seven runs per dataset on a 32 GB Tesla V100, with a validation fraction of 0.1 and test fractions of 0.2 and 0.4 in Tables I and II. This guide provides a runnable configuration for the published script. Exact recovery of the tables requires the original processed inputs, split seeds or saved masks, per-dataset AdaTIDER configurations and baseline launchers. The `Geo-Ada` and `No-Ub` ablations in Table V do not have dedicated launchers in this release. [TKDE paper, Sections VI-A through VI-E](https://xiucheng.org/assets/pdfs/tkde25-adatider.pdf#page=6)

When interpreting results, account for these details of the released script.

- **Evaluation masks and FFT input.** One shuffled index per row is shared by the train, validation and test copies. A shared entry can contribute to metrics if it lies in the test window. Periods are selected from the original matrix supplied to the script, before artificial holdout values are excluded. Both choices affect comparison with experiments using a strictly held-out split. [Mask details](code-walkthrough.md#mask-details)
- **Graph computation.** `spatialloss` applies row-wise softmax directly to the batch's dot products, then computes a degree-normalized affinity and a Laplacian. Equation 18 in the paper applies ReLU before softmax. The script computes the trace on the current batch and divides by the total channel count.
- **Period coefficients.** For harmonic index `i` and period index `j`, coefficient lookup uses `2*i + j*K` and `2*i + 1 + j*K` with `K = season_num`. This indexing shares some coefficient rows across periods when several periods are present.
