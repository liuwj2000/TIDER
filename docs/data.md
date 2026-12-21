# Data preparation

The training scripts accept a two-dimensional floating-point array with shape `(N, T)`, where each row identifies one channel and each column represents one time step. Order the time axis before exporting. Use the same sampling interval for all channels, represent missing values with `NaN`, and preserve real zeros. Observed values should be finite. The loader reads NumPy `.npy` arrays and comma-delimited `.txt` matrices without headers or index columns. In AdaTIDER, `.npy` is truncated to `[:100, :1000]` before splitting. Export a `.txt` for full-matrix AdaTIDER runs.

| Dataset | Input shape | Sampling interval | Source |
| --- | --- | --- | --- |
| Guangzhou | 214 × 500 | 10 minutes | [Urban Traffic Speed Dataset of Guangzhou, China, v1](https://zenodo.org/records/1205229) |
| Solar-Energy | 137 × 52,560 | 10 minutes | [Multivariate time-series data repository](https://github.com/laiguokun/multivariate-time-series-data/tree/master/solar-energy) |
| Westminster | 7,489 × 744 | 1 hour | [Uber Movement Speeds schema and access notes](https://medium.com/uber-movement/working-with-uber-movement-speeds-data-cc01d35937b3) |

Sizes and intervals are from Appendix A.2 and Table 4 of the [ICLR paper](https://openreview.net/pdf?id=rdjeCNUS6TG). The public sources and conversion recipes below produce inputs for the released script. The exact processed files and original masks used for the published runs are not included in this repository.

These same three matrices are used in the TKDE study. See the [AdaTIDER data commands](adatider.md#run-on-public-data) for the full-matrix text format and the additional Westminster-Central case.

## Guangzhou traffic

Download `Data.zip` from the [Zenodo record](https://zenodo.org/records/1205229), extract `tensor.mat`, and run the following command from the repository root.

```sh
python examples/prepare_public_data.py guangzhou path/to/tensor.mat data/guangzhou.npy
```

The converter reads the `tensor` variable with axes road segment, day, and ten-minute slot. It flattens day and slot in chronological order, then takes the final 500 columns, as specified by the original repository README. The source counts only nonzero speeds as observed, so the converter replaces source zeros with `NaN`. Record the output shape and NaN count before training. The exact treatment of naturally missing entries in the original experiment files is unconfirmed.

## Solar-Energy

Download `solar_AL.txt.gz` from the [upstream data repository](https://github.com/laiguokun/multivariate-time-series-data/blob/master/solar-energy/solar_AL.txt.gz). Use the compressed file directly or give the converter its decompressed text.

```sh
python examples/prepare_public_data.py solar path/to/solar_AL.txt.gz data/solar.npy
```

The input has one row per time step. The converter transposes it and preserves zero production. RMSE and MAE include held-out zero observations. The script excludes them from the percentage error.

The converters were checked on Guangzhou Zenodo v1 (`Data.zip` MD5 `9ea898ba4b03043ad5f60d9c7b881c44`) and Solar-Energy (`solar_AL.txt.gz` SHA-256 `1ae9329c3e1032acbb8dd080bfc397c44507006812a715d2788f172820489a1c`). Both resulting matrices had the expected shape and zero NaNs. For Guangzhou this count applies to the final 500 columns rather than to the complete source tensor.

## Westminster Uber Movement Speeds

The paper describes hourly road-segment speeds for Westminster in January 2020. The expected grid has 744 hourly columns and 7,489 segment rows. The original README links to an [example that pivots London hourly speed records into a matrix](https://blog.csdn.net/qq_40206371/article/details/128932640). The walkthrough is a reference for the matrix format. The original `west.txt` and its segment list, spatial filter, treatment of directed segments and duplicate observations are unavailable in this repository. Those details are required to recover the exact rows and values.

If you have the original processed matrix, save it as `data/westminster.npy` or `data/westminster.txt` and check its shape and missing-value count. For a new extraction, record the provider snapshot, the 7,489 segment identifiers or the rule used to choose your segment set, segment direction, speed units, deduplication rules and timezone. Preserve missing hours as `NaN`. The default `London_6mon.npy` path in the released TIDER script refers to an external file. Its name alone does not identify the January 2020 Westminster input.

## Record the input for each run

Keep the source version, processed path, matrix dimensions, dtype, NaN count and file checksum alongside the command and log. To print these fields for an input, run:

```sh
python -c "import hashlib,numpy as np,sys; from pathlib import Path; p=Path(sys.argv[1]); a=np.load(p) if p.suffix=='.npy' else np.loadtxt(p,delimiter=','); print('shape',a.shape,'dtype',a.dtype,'NaNs',np.isnan(a).sum(),'SHA256',hashlib.sha256(p.read_bytes()).hexdigest())" data/guangzhou.npy
```
