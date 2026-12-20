#!/bin/bash
# ==============================================================================
# IsoSpec-GCD Hyperparameter Sensitivity & Seeding Pareto Suite (3 Seeds)
# Target datasets: CUB-200 (`cub`) and Stanford Cars (`scars`)
#
# Evaluates 4 core configurations across seeds 0, 1, 2 (plus gamma curve on CUB):
#   [C0 - Already Done] Boundary Completion + gamma=0.10 + lr_anchor=0.005 + gate=1.0
#   [C1 - Peak Discovery Config] Internal Seeding + gamma=0.20 + lr_anchor=0.02 + gate=0.5
#   [C2 - Strict Budget |C|=B]   Strict-B Seeding + gamma=0.20 + lr_anchor=0.02 + gate=0.5
#   [C3 - Gamma Sensitivity]     gamma in {0.05, 0.20, 0.50} across seeds 0, 1, 2
#   [C4 - De-leaking Robustness] deleak=remove_new across seeds 0, 1, 2
# ==============================================================================
set -e

CUDA_ID=${CUDA_ID:-0}
EPOCHS=${EPOCHS:-200}
BATCH_SIZE=${BATCH_SIZE:-128}
NUM_WORKERS=${NUM_WORKERS:-4}

if [ "$#" -ge 1 ]; then
    DATASETS=("$@")
else
    DATASETS=("cub" "scars")
fi

cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
ulimit -n 65535 2>/dev/null || true

echo "=================================================================="
echo "[IsoSpec-GCD Sensitivity & Pareto Grid] GPU: cuda:${CUDA_ID}"
echo "Datasets: ${DATASETS[*]} | Seeds: 0, 1, 2 | Epochs: ${EPOCHS}"
echo "Started at: $(date)"
echo "=================================================================="

for DS in "${DATASETS[@]}"; do
    # ------------------------------------------------------------------
    # 1. Config C1 (Peak Novel Discovery: Internal-Append + gamma=0.20 + lr_anchor=0.02 + gate=0.5)
    #    Reproduces the high-discovery regime (81.14% CUB / 89.45% Scars) across all 3 seeds
    # ------------------------------------------------------------------
    echo ""
    echo ">>> [${DS} | Config C1: Peak Discovery (gamma=0.20, lr_anchor=0.02, gate=0.5, internal_append)]"
    for SEED in 0 1 2; do
        python train_isospec.py \
            --exp_id "${DS}_grid_C1_g020_lr002_gate05_intApp_ep${EPOCHS}_seed${SEED}" \
            --dataset_name "$DS" \
            --dictionary_name textgcd_tags_dictionary.csv \
            --deleak_mode none \
            --seeding_mode internal_append \
            --smooth_temp_scale 0.20 \
            --anchor_lr 0.02 \
            --anchor_gate_scale 0.50 \
            --epochs "$EPOCHS" \
            --batch_size "$BATCH_SIZE" \
            --num_workers "$NUM_WORKERS" \
            --seed "$SEED" \
            --cuda_dev "$CUDA_ID"
    done

    # ------------------------------------------------------------------
    # 2. Config C2 (Strict Rank-Safe Budget |C|=B: internal_strict + gamma=0.20 + lr_anchor=0.02 + gate=0.5)
    #    Eliminates old-class tail bloat on Stanford Cars (|C|=367 -> strict |C|=B) across 3 seeds
    # ------------------------------------------------------------------
    echo ""
    echo ">>> [${DS} | Config C2: Strict Budget |C|=B (gamma=0.20, lr_anchor=0.02, gate=0.5, internal_strict)]"
    for SEED in 0 1 2; do
        python train_isospec.py \
            --exp_id "${DS}_grid_C2_g020_lr002_gate05_intStrict_ep${EPOCHS}_seed${SEED}" \
            --dataset_name "$DS" \
            --dictionary_name textgcd_tags_dictionary.csv \
            --deleak_mode none \
            --seeding_mode internal_strict \
            --smooth_temp_scale 0.20 \
            --anchor_lr 0.02 \
            --anchor_gate_scale 0.50 \
            --epochs "$EPOCHS" \
            --batch_size "$BATCH_SIZE" \
            --num_workers "$NUM_WORKERS" \
            --seed "$SEED" \
            --cuda_dev "$CUDA_ID"
    done

    # ------------------------------------------------------------------
    # 3. Config C3 (vMF Concentration / Temperature Sensitivity: gamma in {0.05, 0.20, 0.50} on Boundary Completion)
    #    Combined with existing gamma=0.10 and No-Anchor (gamma=0), forms a complete 5-point sensitivity curve!
    # ------------------------------------------------------------------
    for GAMMA in "0.05" "0.20" "0.50"; do
        GTAG=${GAMMA/./}
        echo ""
        echo ">>> [${DS} | Config C3: Temperature Sensitivity gamma=${GAMMA} (seeds 0, 1, 2)]"
        for SEED in 0 1 2; do
            python train_isospec.py \
                --exp_id "${DS}_grid_C3_gamma${GTAG}_ep${EPOCHS}_seed${SEED}" \
                --dataset_name "$DS" \
                --dictionary_name textgcd_tags_dictionary.csv \
                --deleak_mode none \
                --seeding_mode boundary_completion \
                --smooth_temp_scale "$GAMMA" \
                --epochs "$EPOCHS" \
                --batch_size "$BATCH_SIZE" \
                --num_workers "$NUM_WORKERS" \
                --seed "$SEED" \
                --cuda_dev "$CUDA_ID"
        done
    done
done

python utils/export_paper_artifacts.py

echo "=================================================================="
echo "[IsoSpec-GCD Sensitivity & Pareto Grid] ALL COMPLETED at $(date)"
echo "=================================================================="
