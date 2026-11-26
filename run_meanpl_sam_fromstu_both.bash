#!/bin/bash
# 用法: bash run_kfold_2stu_gate_feat.sh
# 顺序执行 B -> C -> D 三个 target；每个 target 内 fold 0-3 四卡并行，再跑 fold 4。
# 可用环境变量覆盖: TARGETS="B C D" NOTE=... EPOCH=... SAM_WEIGHT=... 等

cd "$(dirname "$0")"
export PYTHONPATH=.

OUT_ROOT=${OUT_ROOT:-"$(pwd)/logs_target"}
TARGETS=${TARGETS:-"D"}
NOTE=${NOTE:-meanpl_both_sam_fromStu_sample1}
EPOCH=${EPOCH:-20}
INTERVAL_VALID=${INTERVAL_VALID:-5}
SAM_WEIGHT=${SAM_WEIGHT:-0.05}
SAMPLE_TIMES=${SAMPLE_TIMES:-1}
MODEL_FILE=${MODEL_FILE:-logs_train/mms/A/checkpoint_80.pth.tar}

# run_fold <target> <fold> <gpu>
run_fold() {
    target=$1
    fold=$2
    gpu=$3
    echo "[$(date '+%F %T')] ${target} fold ${fold} -> GPU ${gpu}"
    python method/mms/meanpl_sam_both_fromStu.py \
        --target "${target}" \
        --gpu "${gpu}" \
        --out-root "${OUT_ROOT}" \
        --fold-json "./kfold_splits/mms/kfold_${target}.json" \
        --model-file "${MODEL_FILE}" \
        --fold-id "${fold}" \
        --note "${NOTE}" \
        --epoch "${EPOCH}" \
        --interval-valid "${INTERVAL_VALID}" \
        --sam-loss-weight "${SAM_WEIGHT}" \
        --sample-times "${SAMPLE_TIMES}" \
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
