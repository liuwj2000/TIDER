"""Convert Guangzhou or Solar-Energy source files to TIDER's matrix format."""

import argparse
from pathlib import Path

import numpy as np


def load_guangzhou(source):
    from scipy.io import loadmat

    tensor = loadmat(source)["tensor"].astype(np.float32)
    if tensor.shape != (214, 61, 144):
        raise ValueError(f"Expected Guangzhou tensor (214, 61, 144), got {tensor.shape}")
    # Count only observed speeds. The publisher uses zero for absent records.
    matrix = tensor.reshape(214, 61 * 144)[:, -500:]
    matrix[matrix == 0] = np.nan
    return matrix


def load_solar(source):
    # loadtxt handles both the publisher's gzip file and its decompressed text.
    time_by_channel = np.loadtxt(source, delimiter=",", dtype=np.float32)
    if time_by_channel.shape != (52560, 137):
        raise ValueError(f"Expected Solar-Energy matrix (52560, 137), got {time_by_channel.shape}")
    return time_by_channel.T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("guangzhou", "solar"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="Output .npy or .txt file")
    args = parser.parse_args()
    if args.output.suffix not in (".npy", ".txt"):
        parser.error("output must have a .npy or .txt extension")

    if args.dataset == "guangzhou":
        matrix = load_guangzhou(args.source)
    else:
        matrix = load_solar(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".npy":
        np.save(args.output, matrix)
    else:
        np.savetxt(args.output, matrix, delimiter=",", fmt="%.9g")

    print(f"Wrote {args.output}: shape={matrix.shape}, NaNs={np.isnan(matrix).sum()}")


if __name__ == "__main__":
    main()
