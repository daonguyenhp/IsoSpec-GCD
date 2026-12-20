# IsoSpec-GCD: Rank-Safe Dual Gram Spectral Selection and Cayley-Orthogonal Semantic Anchoring for Generalized Category Discovery

Official PyTorch implementation of **IsoSpec-GCD**, a two-phase multimodal Generalized Category Discovery (GCD) framework built on two mathematically grounded pillars:

1. **Phase I — Exact Dual Gram Eigendecomposition & Rank-Safe Spectral Selection (`spectral_selection.py`):**
   - **Exact Dual Gram Spectral Equivalence:** Computes exact principal eigenpairs $(\lambda_m, v_m)$ of the centered cross-modal concept covariance $C = \frac{1}{N-1} P_c^\top P_c \in \mathbb{R}^{M \times M}$ via the $N \times N$ Dual Gram matrix $G = \frac{1}{N-1} P_c P_c^\top$ in $\mathcal{O}(N^2 M + N^3)$ and $\mathcal{O}(N^2)$ memory whenever $N < M$.
   - **Rank-Safe Budget Floor & Boundary Completion:** Enforces the Simplex ETF linear-separability rank floor $B = \min(M, \max(j^*, K))$ and completes the supervised boundary $\mathcal{C} = \mathcal{C}_{\text{top-}B} \cup \mathcal{Y}_{\text{old}}$ so $|\mathcal{C}| \ge B \ge K$, preventing subspace rank collapse under strict open-world de-leaking (`deleak=remove_new`).
   - **Universal Dictionary Hygiene (`dictionary_hygiene.py`):** Dataset-agnostic alphanumeric validation (`min_chars=2`) and canonical surface-form deduplication.

2. **Phase II — Cayley-Orthogonal Semantic Anchoring (`model.py`):**
   - **Parameter-Free vMF Smooth Semantic Mixture:** Computes $u(x) = \operatorname{norm}(p^{(\gamma)}(x) T_{\mathcal{C}} - \mu_T) \in \mathbb{S}^{d_{\text{text}}-1}$ using the fixed native temperature ratio $\gamma = \tau_{\text{KD}} / \tau_{\text{cls}} = 0.01 / 0.10 = 0.10$.
   - **Stiefel-Cayley Isometric Projection:** Parameterizes $Q \in \operatorname{St}(d_{\text{out}}, d_{\text{text}})$ ($Q^\top Q = I_{d_{\text{text}}}$) via the skew-symmetric Cayley transform so $\|Q u(x)\|_2 = \|u(x)\|_2 = 1$ identically.
   - **Zero-Initialized Flamingo Residual Gate:** Fuses $\operatorname{proj}(z_{\text{cm}}) = \text{out}_{\text{res}} + \tanh(\alpha)\,\|\text{out}_{\text{res}}\|_2^{\text{detach}} \cdot Q u(x)$ with $\alpha_0 = 0$ under standard two-group SGD ($\eta_{\text{backbone}} = 0.005, \eta_{\text{head}} = 0.1$).

---

## Repository Structure

```text
IsoSpec-GCD/
├── config.py                    # Global configuration, dataset aliases & path resolution
├── dictionary_hygiene.py        # Universal dataset-agnostic lexical hygiene & prompt formatting
├── spectral_selection.py        # Phase I: Exact Dual Gram eigendecomposition & rank-safe selection
├── spectral_filtering.py        # Phase I standalone CLI wrapper
├── model.py                     # Phase II: Stiefel-Cayley anchored projection & bidirectional KL loss
├── train_isospec.py             # End-to-end training & evaluation engine
├── isospecgcd.py                # CLI entry point (mirrors train_isospec.py)
├── clip/                        # OpenAI CLIP utilities & tokenizer
├── data/                        # Standard SSB GCD dataset loaders & splits
├── dataset_class_names/         # Known/novel split class name files
├── dictionaries/                # External concept dictionaries (TextGCD Tags, OpenImagesV7)
├── scripts/
│   ├── run_benchmark_suite.py   # Multi-dataset / multi-seed benchmark runner
│   ├── run_hyperparam_grid.sh   # vMF concentration (gamma) & seeding sensitivity grid
│   └── benchmark_phase1.py      # Controlled Phase-I Primal vs. Low-Rank vs. Dual Gram benchmark
├── utils/
│   ├── cluster_and_log_utils.py # Hungarian clustering evaluation (All / Old / New)
│   ├── export_paper_artifacts.py# CSV, paired t-test, LaTeX table & figure exporter
│   ├── general_utils.py         # Training utilities & meters
│   ├── save_old_class_names.py  # Known-class name extraction helper
│   └── sota_benchmarks.py       # Reference SOTA tables
├── results/                     # Verified 3-seed CSV summaries & paired t-tests
├── environment.yml              # Conda environment specification
└── requirements.txt             # Pip dependencies
```

---

## Main Results (3-Seed Mean ± Std, Fixed Default $\gamma = 0.10$)

All results below are averaged over three fixed random seeds (`{0, 1, 2}`) on NVIDIA RTX A6000 GPUs under identical 200-epoch schedules and `TextGCD Tags` (`deleak=none`). Full per-run logs and statistical tests are provided in [`results/main_aggregated.csv`](results/main_aggregated.csv), [`results/all_runs.csv`](results/all_runs.csv), and [`results/paired_ttest.csv`](results/paired_ttest.csv).

| Dataset | Method | All (%) | Old (%) | New (%) |
| :--- | :--- | :---: | :---: | :---: |
| **CUB-200-2011** | SpectralGCD* (Official Code) | 79.4 ± 0.7 | **80.7 ± 0.6** | 78.7 ± 1.4 |
| | **IsoSpec-GCD (Ours)** | **79.6 ± 0.3** | 80.4 ± 0.4 | **79.2 ± 0.3** |
| **Stanford Cars** | SpectralGCD* (Official Code) | **88.4 ± 0.9** | 94.2 ± 0.3 | **85.6 ± 1.4** |
| | **IsoSpec-GCD (Ours)** | 88.3 ± 0.6 | **95.1 ± 0.6** | 84.9 ± 1.1 |
| **FGVC-Aircraft** | SpectralGCD* (Official Code) | 62.1 ± 1.4 | **64.3 ± 0.3** | 61.1 ± 2.1 |
| | **IsoSpec-GCD (Ours)** | **63.1 ± 0.8** | 64.0 ± 1.8 | **62.6 ± 1.1** |
| **CIFAR-10** | SpectralGCD* (Official Code) | 98.5 ± 0.0 | 96.6 ± 0.1 | **99.4 ± 0.0** |
| | **IsoSpec-GCD (Ours)** | **98.5 ± 0.0** | **96.8 ± 0.1** | **99.4 ± 0.0** |
| **CIFAR-100** | SpectralGCD* (Official Code) | 85.2 ± 0.4 | 87.5 ± 0.4 | 80.7 ± 0.6 |
| | **IsoSpec-GCD (Ours)** | **85.8 ± 0.5** | **87.6 ± 0.3** | **82.2 ± 2.1** |
| **ImageNet-100** | SpectralGCD* (Official Code) | **91.0 ± 1.7** | 94.8 ± 0.7 | **89.2 ± 2.3** |
| | **IsoSpec-GCD (Ours)** | 90.8 ± **0.1** | **95.1 ± 0.1** | 88.7 ± **0.1** |

---

## Installation

```bash
conda env create -f environment.yml
conda activate isospec-gcd
# Or via pip:
pip install -r requirements.txt
```

Set the dataset root directory (or place datasets under `./data/`):
```bash
export ISOSPEC_LOCAL_DATA_ROOT=/path/to/datasets
```

---

## Usage

### 1. Train & Evaluate IsoSpec-GCD (Single Dataset)
```bash
python train_isospec.py \
    --dataset_name cub \
    --dictionary_name textgcd_tags_dictionary.csv \
    --deleak_mode none \
    --epochs 200 \
    --batch_size 128 \
    --seed 0 \
    --cuda_dev 0
```

### 2. Open-World Novel-Class De-Leaking Audit (`remove_new`)
```bash
python train_isospec.py \
    --dataset_name cub \
    --dictionary_name openimages_dictionary.csv \
    --deleak_mode remove_new \
    --epochs 200 \
    --seed 0 \
    --cuda_dev 0
```

### 3. Hyperparameter Sensitivity ($\gamma$) & Phase-I Dual Gram Benchmark
```bash
# 5-point vMF concentration sensitivity sweep (3 seeds)
bash scripts/run_hyperparam_grid.sh cub

# Controlled Phase-I eigensolver benchmark (Primal vs. Low-Rank vs. Dual Gram)
python scripts/benchmark_phase1.py --datasets cub scars aircraft --cuda_dev 0
```

### 4. Export Aggregated Tables & Figures
```bash
python utils/export_paper_artifacts.py
```

---

## Baseline Reproduction & Acknowledgements

To respect upstream licensing and keep this repository clean, we do **not** vendor the original `SpectralGCD` codebase. All `SpectralGCD*` baseline results were reproduced directly from the official [SpectralGCD repository](https://github.com/miccunifi/SpectralGCD) under identical hardware, splits, and random seeds (`{0, 1, 2}`). Our dataset loaders and parametric GCD head follow [SimGCD](https://github.com/CVMI-Lab/SimGCD) and [SpectralGCD](https://github.com/miccunifi/SpectralGCD).
