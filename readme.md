# TIDER and AdaTIDER

TIDER fills missing entries in multivariate time series using low-rank matrix factorization with trend, seasonality and local bias. AdaTIDER extends the model by estimating multiple periods from the data and adding cross-channel regularization. [TIDER at ICLR 2023](https://openreview.net/forum?id=rdjeCNUS6TG) · [AdaTIDER in IEEE TKDE](https://doi.org/10.1109/TKDE.2025.3558405)

## Repository structure

```text
.
├── TIDER.py                       # TIDER training and evaluation
├── adaTIDER.py                    # AdaTIDER training and evaluation
├── requirements.txt
├── readme.md
├── .gitignore
├── docs/
│   ├── tider.md                   # TIDER experiments and shared CLI reference
│   ├── adatider.md                # AdaTIDER experiments and model walkthrough
│   ├── data.md                    # Data sources and preparation
│   ├── code-walkthrough.md         # Shared code path, tensor shapes and masks
│   └── reproduction.md            # Links from the former guide URL
└── examples/
    ├── make_demo_data.py          # Generate a small synthetic matrix
    └── prepare_public_data.py     # Convert Guangzhou and Solar-Energy data
```

## Run a small example on CPU

From the repository root, create a Python 3.12 environment.

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in PowerShell. If activation is unavailable, use the environment's Python executable directly. On Linux and Windows, install the CPU build and dependencies with the following commands.

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

On macOS, use `python -m pip install torch==2.5.1` followed by `python -m pip install -r requirements.txt`. The original release used Python 3.6.9 and PyTorch 1.9.0+cu111. The commands above provide a separate environment for inspecting and running the released scripts on CPU. For CUDA builds, see the [PyTorch installation instructions for 2.5.1](https://pytorch.org/get-started/previous-versions/#v251).

Generate a 6-channel, 96-step synthetic matrix and run both entry points. Each command uses one line in Bash or PowerShell.

```sh
python examples/make_demo_data.py runs/demo.txt
python TIDER.py --datadir runs/demo.txt --device cpu --save_path runs/tider-demo.pt --n_test 96 --num_epochs 5 --batch_size 6 --dim_size 8 --bias_dimension 2 --seasonality 24 --season_num 3 --learning_rate 0.01
python adaTIDER.py --datadir runs/demo.txt --device cpu --save_path runs/adatider-demo.pt --n_test 96 --num_epochs 5 --batch_size 6 --dim_size 10 --bias_dimension 2 --season_num 3 --topk_freq 2 --learning_rate 0.01
```

Each training command prints the input shape, best epoch index, learned trend and seasonality weights, and finite RMSE, MAE and `MAEP` (the script's label for MAPE). It writes the best validation checkpoint to `--save_path`. The example checks data loading, training, checkpoint reload and evaluation. Metric values vary because the entry points do not seed Python's shuffle.

## Use a different dataset

Pass a floating-point matrix of shape `(N, T)`, with channels in rows, ordered time steps in columns, and `NaN` for missing values. Use a headerless, comma-delimited `.txt` or a NumPy `.npy` file. AdaTIDER slices `.npy` inputs to the first 100 rows and 1,000 columns. Supply `.txt` to use the entire matrix in AdaTIDER. Set `--n_test` to the number of final columns to score (set it to `T` for scoring across the whole time span), and create the checkpoint's parent directory before running.

- [Data sources and preparation](docs/data.md) covers Guangzhou, Solar-Energy and Westminster.
- [TIDER experiment and reproduction guide](docs/tider.md) covers the ICLR settings, shared CLI options, metrics and determinism.
- [AdaTIDER reproduction guide](docs/adatider.md) covers the TKDE experiment protocol, full-matrix inputs, FFT-based period selection, the graph penalty and a seeded Guangzhou run.
- [Code walkthrough](docs/code-walkthrough.md) maps the paper's components to the released implementation and describes the split and frequency estimation behavior.

## Citation

```bibtex
@inproceedings{liu2023multivariate,
  title={Multivariate Time-series Imputation with Disentangled Temporal Representations},
  author={Liu, Shuai and Li, Xiucheng and Cong, Gao and Chen, Yile and Jiang, Yue},
  booktitle={International Conference on Learning Representations},
  year={2023},
  url={https://openreview.net/forum?id=rdjeCNUS6TG}
}

@article{liu2025disentangling,
  title={Disentangling Dynamics: Advanced, Scalable and Explainable Imputation for Multivariate Time Series},
  author={Liu, Shuai and Li, Xiucheng and Chen, Yile and Jiang, Yue and Cong, Gao},
  journal={IEEE Transactions on Knowledge and Data Engineering},
  year={2025},
  doi={10.1109/TKDE.2025.3558405}
}
```
