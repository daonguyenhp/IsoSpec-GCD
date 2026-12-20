# IsoSpec-GCD

Official PyTorch implementation of **IsoSpec-GCD: Rank-Safe Dual Gram Spectral Selection and Cayley-Orthogonal Semantic Anchoring for Generalized Category Discovery**.

## Overview

IsoSpec-GCD improves two-phase multimodal GCD (`SpectralGCD`) with two core components:
1. **Phase I — Rank-Safe Dual Gram Selection (`spectral_selection.py`):** Solves the exact $N \times N$ Dual Gram eigensystem when $N < M$ ($\mathcal{O}(N^2)$ memory, $100\%$ exact primal equivalence) and enforces the Simplex ETF rank floor $|\mathcal{C}| \ge B = \min(M, \max(j^*, K))$.
2. **Phase II — Cayley-Orthogonal Semantic Anchoring (`model.py`):** Embeds a smooth vMF concept mixture ($\gamma = \tau_{\text{KD}} / \tau_{\text{cls}} = 0.10$) via a Stiefel-Cayley projection $Q \in \operatorname{St}(768, 512)$ coupled with a zero-initialized $\tanh(\alpha)$ gate.

## Main Results (3-Seed Mean ± Std, Fixed $\gamma = 0.10$)

Evaluated on `TextGCD Tags` (`deleak=none`) across seeds `{0, 1, 2}` on NVIDIA RTX A6000. Full logs are in [`results/`](results/).

| Dataset | Method | All (%) | Old (%) | New (%) |
| :--- | :--- | :---: | :---: | :---: |
| **CUB-200** | SpectralGCD* | 79.4 ± 0.7 | **80.7 ± 0.6** | 78.7 ± 1.4 |
| | **IsoSpec-GCD** | **79.6 ± 0.3** | 80.4 ± 0.4 | **79.2 ± 0.3** |
| **Stanford Cars** | SpectralGCD* | **88.4 ± 0.9** | 94.2 ± 0.3 | **85.6 ± 1.4** |
| | **IsoSpec-GCD** | 88.3 ± 0.6 | **95.1 ± 0.6** | 84.9 ± 1.1 |
| **FGVC-Aircraft** | SpectralGCD* | 62.1 ± 1.4 | **64.3 ± 0.3** | 61.1 ± 2.1 |
| | **IsoSpec-GCD** | **63.1 ± 0.8** | 64.0 ± 1.8 | **62.6 ± 1.1** |
| **CIFAR-10** | SpectralGCD* | 98.5 ± 0.0 | 96.6 ± 0.1 | **99.4 ± 0.0** |
| | **IsoSpec-GCD** | **98.5 ± 0.0** | **96.8 ± 0.1** | **99.4 ± 0.0** |
| **CIFAR-100** | SpectralGCD* | 85.2 ± 0.4 | 87.5 ± 0.4 | 80.7 ± 0.6 |
| | **IsoSpec-GCD** | **85.8 ± 0.5** | **87.6 ± 0.3** | **82.2 ± 2.1** |
| **ImageNet-100** | SpectralGCD* | **91.0 ± 1.7** | 94.8 ± 0.7 | **89.2 ± 2.3** |
| | **IsoSpec-GCD** | 90.8 ± **0.1** | **95.1 ± 0.1** | 88.7 ± **0.1** |

## Setup & Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt
export ISOSPEC_LOCAL_DATA_ROOT=/path/to/datasets

# 2. Train IsoSpec-GCD (default gamma=0.10)
python train_isospec.py --dataset_name cub --dictionary_name textgcd_tags_dictionary.csv --deleak_mode none --epochs 200 --seed 0

# 3. Open-world de-leaking audit (remove_new)
python train_isospec.py --dataset_name cub --dictionary_name openimages_dictionary.csv --deleak_mode remove_new --epochs 200 --seed 0

# 4. Sensitivity grid & Phase-I Dual Gram benchmark
bash scripts/run_hyperparam_grid.sh cub
python scripts/benchmark_phase1.py --datasets cub scars aircraft --cuda_dev 0
```

## Acknowledgements

Built upon [SpectralGCD](https://github.com/miccunifi/SpectralGCD) and [SimGCD](https://github.com/CVMI-Lab/SimGCD). All `SpectralGCD*` baseline results were reproduced directly from the official `SpectralGCD` repository under identical splits and seeds.
