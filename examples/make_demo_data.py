"""Write a small deterministic channel-by-time matrix for the README example."""

import argparse
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Output .txt file")
    output = parser.parse_args().output
    if output.suffix != ".txt":
        parser.error("output must have a .txt extension")

    time = np.arange(96)
    channel = np.arange(6)[:, None]
    matrix = (
        20.0 + channel + 0.02 * time
        + (2.0 + 0.1 * channel) * np.sin(2 * np.pi * time / 24)
        + 0.75 * np.cos(2 * np.pi * time / 12)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(output, matrix, delimiter=",", fmt="%.8f")
    print(f"Wrote {output} with shape {matrix.shape}")


if __name__ == "__main__":
    main()
