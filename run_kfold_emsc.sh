#!/bin/bash
# 用法: bash run_kfold_mt.sh
# 仅使用 GPU 0/1，每次最多并行跑 2 个 fold

cd "$(dirname "$0")"
export PYTHONPATH=.

TARGET=B
FOLD_JSON=./kfold_splits/mms/kfold_${TARGET}.json
NOTE=EMSC_noSkip_v5

# run_fold <fold编号> <GPU编号>
run_fold() {
    fold=$1
    gpu=$2
    echo "fold ${fold} -> GPU ${gpu}"
    python method/mms/emsc.py \
        --target "${TARGET}" \
        --gpu "${gpu}" \
        --model-file logs_train/mms/A/source_model_mms.tar \
        --fold-json "${FOLD_JSON}" \
        --fold-id "${fold}" \
        --note "${NOTE}" \
        --lr 5e-4 \
        --batch-size 4 \
        --model-ema-rate 0.98 \
        --epoch 20 \
        --interval-valid 5 \
        --pseudo-label-threshold 0.75 \
        --intensity 0.1 \
        --seg-1 0.3 \
        --seg-2 0.1 \
        --margin 0.1 \
        --skip-empty-slices False
}

run_fold 0 0 & 
run_fold 1 1 & 
run_fold 2 2 & 
run_fold 3 3 &
wait

run_fold 4 0
