#!/bin/bash
# 用法: bash run_kfold_2stu_gate_feat.sh
# 顺序执行 B -> C -> D 三个 target；每个 target 内 fold 0-3 四卡并行，再跑 fold 4。
# 可用环境变量覆盖: TARGETS="B C D" NOTE=... EPOCH=... SAM_WEIGHT=... 等

cd "$(dirname "$0")"
export PYTHONPATH=.

OUT_ROOT=${OUT_ROOT:-"$(pwd)/logs_target"}
TARGETS=${TARGETS:-"C D"}
NOTE=${NOTE:-MT98_2stu_gate_feat_sam}
EPOCH=${EPOCH:-20}
INTERVAL_VALID=${INTERVAL_VALID:-5}
USE_SAM=${USE_SAM:-1}
SAM_WEIGHT=${SAM_WEIGHT:-0.05}
SAMPLE_TIMES=${SAMPLE_TIMES:-3}
SAM_WARMUP_EPOCHS=${SAM_WARMUP_EPOCHS:-0}
EMA_BETA_MODE=${EMA_BETA_MODE:-loss}
EMA_BETA_MIN=${EMA_BETA_MIN:-0.3}
EMA_BETA_MAX=${EMA_BETA_MAX:-0.7}
EMA_BETA_WARMUP=${EMA_BETA_WARMUP:-0}
EMA_BETA_MOMENTUM=${EMA_BETA_MOMENTUM:-0.5}
MODEL_FILE=${MODEL_FILE:-logs_train/mms/A/checkpoint_80.pth.tar}

# run_fold <target> <fold> <gpu>
run_fold() {
    target=$1
    fold=$2
    gpu=$3
    echo "[$(date '+%F %T')] ${target} fold ${fold} -> GPU ${gpu}"
    python method/mms/meanpl_sam.py \
        --target "${target}" \
        --gpu "${gpu}" \
        --out-root "${OUT_ROOT}" \
        --fold-json "./kfold_splits/mms/kfold_${target}.json" \
        --model-file "${MODEL_FILE}" \
        --fold-id "${fold}" \
        --note "${NOTE}" \
        --epoch "${EPOCH}" \
        --interval-valid "${INTERVAL_VALID}" \
        --use-sam "${USE_SAM}" \
        --sam-loss-weight "${SAM_WEIGHT}" \
        --sample-times "${SAMPLE_TIMES}" \
        --sam-warmup-epochs "${SAM_WARMUP_EPOCHS}" \
        --ema-beta-mode "${EMA_BETA_MODE}" \
        --ema-beta-min "${EMA_BETA_MIN}" \
        --ema-beta-max "${EMA_BETA_MAX}" \
        --ema-beta-warmup-epochs "${EMA_BETA_WARMUP}" \
        --ema-beta-momentum "${EMA_BETA_MOMENTUM}" \
        --pl-source mean
}

for TARGET in ${TARGETS}; do
    FOLD_JSON="./kfold_splits/mms/kfold_${TARGET}.json"
    if [ ! -f "${FOLD_JSON}" ]; then
        echo "[skip] ${TARGET}: ${FOLD_JSON} not found" >&2
        continue
    fi

    mkdir -p "${OUT_ROOT}/mms/${TARGET}/${NOTE}"
    echo "==================== target ${TARGET} start ===================="

    run_fold "${TARGET}" 0 0 &
    run_fold "${TARGET}" 1 1 &
    run_fold "${TARGET}" 2 2 &
    run_fold "${TARGET}" 3 3 &
    wait

    run_fold "${TARGET}" 4 0

    echo "[$(date '+%F %T')] target ${TARGET} done"
done
