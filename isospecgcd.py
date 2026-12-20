"""Training and evaluation entry point for IsoSpec-GCD (mirrors SpectralGCD's `spectralgcd.py`).

Usage:
    python isospecgcd.py --dataset_name cub --epochs 200 --seed 0
"""

from train_isospec import build_parser, main, run_experiment

__all__ = ["build_parser", "main", "run_experiment"]

if __name__ == "__main__":
    main()
