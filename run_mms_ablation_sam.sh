#!/bin/bash
# 用法: bash run_mms_ablation_sam.sh
#
# M&MS (target=D) 六组对比实验，全部写到 logs_target/mms/D/ablation/<variant>/fold_<id>：
#   1. mt_teacher   mean teacher(单学生) + teacher pseudo label
#   2. mt_mean      mean teacher(单学生) + mean(teacher+student) pseudo label
#   3. 2stu_teacher 双学生 MeanPL       + teacher pseudo label
#   4. 2stu_mean    双学生 MeanPL       + mean(teacher+2students) pseudo label
#   5. sam_s1       MeanPL + SAM 仅监督 student 1
#   6. sam_both     MeanPL + SAM 监督 student 1 和 student 2
#
# 可用环境变量覆盖: TARGET GPUS K EPOCH INTERVAL_VALID OUT_ROOT NOTE_PREFIX
#                   VARIANTS SAM_WEIGHT SAMPLE_TIMES MODEL_FILE

cd "$(dirname "$0")"
export PYTHONPATH=.

TARGET=${TARGET:-D}
GPUS=(${GPUS:-0 1 2 3})
K=${K:-5}
OUT_ROOT=${OUT_ROOT:-"$(pwd)/logs_target"}
NOTE_PREFIX=${NOTE_PREFIX:-ablation}
# VARIANTS=${VARIANTS:-"mt_teacher mt_mean 2stu_teacher 2stu_mean sam_s1 sam_both"}
VARIANTS=${VARIANTS:-"mt_teacher mt_mean 2stu_teacher 2stu_mean sam_s1_teacher sam_s1_mean sam_both_teacher sam_both_mean"}

EPOCH=${EPOCH:-20}
INTERVAL_VALID=${INTERVAL_VALID:-1}
MODEL_FILE=${MODEL_FILE:-logs_train/mms/A/source_model_mms.tar}
SAM_WEIGHT=${SAM_WEIGHT:-0.05}
SAMPLE_TIMES=${SAMPLE_TIMES:-3}

FOLD_JSON="./kfold_splits/mms/kfold_${TARGET}.json"

# run_fold <variant> <fold> <gpu>
run_fold() {
    variant=$1
    fold=$2
    gpu=$3

    note="${NOTE_PREFIX}/${variant}"
    echo "[$(date '+%F %T')] ${variant} fold ${fold} -> GPU ${gpu}"

    common=(
        --target "${TARGET}"
        --gpu "${gpu}"
        --out-root "${OUT_ROOT}"
        --model-file "${MODEL_FILE}"
        --fold-json "${FOLD_JSON}"
        --fold-id "${fold}"
        --note "${note}"
        --epoch "${EPOCH}"
        --interval-valid "${INTERVAL_VALID}"
        --lr 5e-4
        --model-ema-rate 0.98
        --skip-empty-slices False
    )

    case "${variant}" in
        mt_teacher|mt_mean)
            python method/mms/mt.py "${common[@]}" \
                --pl-source "${variant#mt_}" \
                --pseudo-label-threshold 0.75
            ;;
        2stu_teacher|2stu_mean)
            python method/mms/meanpl.py "${common[@]}" \
                --pl-source "${variant#2stu_}" \
                --pseudo-label-threshold 0.75 \
                --cons-lambda 1.0
            ;;
        sam_s1_teacher|sam_s1_mean)
            python method/mms/meanpl_sam.py "${common[@]}" \
                --sam-loss-weight "${SAM_WEIGHT}" \
                --sample-times "${SAMPLE_TIMES}" \
                --pl-source "${variant#sam_s1_}"
            ;;
        sam_both_teacher|sam_both_mean)
            python method/mms/meanpl_sam_both.py "${common[@]}" \
                --sam-loss-weight "${SAM_WEIGHT}" \
                --sample-times "${SAMPLE_TIMES}" \
                --pl-source "${variant#sam_both_}"
            ;;
        *)
            echo "[error] unknown variant: ${variant}" >&2
            return 1
            ;;
    esac
}

if [ ! -f "${FOLD_JSON}" ]; then
    echo "[error] ${FOLD_JSON} not found" >&2
    exit 1
fi

mkdir -p "${OUT_ROOT}/mms/${TARGET}/${NOTE_PREFIX}"

for VARIANT in ${VARIANTS}; do
    echo "==================== ${VARIANT} start ===================="

    pids=()
    for ((fold = 0; fold < K - 1; fold++)); do
        gpu=${GPUS[$((fold % ${#GPUS[@]}))]}
        run_fold "${VARIANT}" "${fold}" "${gpu}" &
        pids+=($!)
    done

    failed=0
    for pid in "${pids[@]}"; do
        wait "${pid}" || failed=1
    done
    if [ "${failed}" -ne 0 ]; then
        echo "[warn] ${VARIANT}: some folds (0..$((K - 2))) failed" >&2
    fi

    if [ "${K}" -gt 1 ]; then
        run_fold "${VARIANT}" "$((K - 1))" "${GPUS[0]}" || \
            echo "[warn] ${VARIANT}: fold $((K - 1)) failed" >&2
    fi

    echo "[$(date '+%F %T')] ${VARIANT} done"
done
