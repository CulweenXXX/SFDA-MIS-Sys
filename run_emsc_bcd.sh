#!/usr/bin/env bash
# Run EMSC on MMS target domains B, C and D with one hyperparameter set.
#
# Defaults:
#   targets = B C D
#   folds   = 0 1 2 3 4
#   gpus    = 0 1 2 3
#
# Examples:
#   bash run_emsc_bcd.sh
#   FOLDS="0" bash run_emsc_bcd.sh
#   TARGETS="B C D" GPUS="0 1 2 3" bash run_emsc_bcd.sh
#   NOTE=EMSC_bcd_final bash run_emsc_bcd.sh
#   SEG1=0.5 SEG2=0.3 MARGIN=0.2 MARGIN_MAX=0.1 INTENSITY=0.1 bash run_emsc_bcd.sh
#   DRY_RUN=1 bash run_emsc_bcd.sh
#   SKIP_EXISTING=1 bash run_emsc_bcd.sh

set -uo pipefail

cd "$(dirname "$0")"
export PYTHONPATH=.

PYTHON="${PYTHON:-python}"
MODEL_FILE="${MODEL_FILE:-logs_train/mms/A/source_model_mms.tar}"

read -ra TARGETS <<< "${TARGETS:-B C}"
read -ra FOLDS <<< "${FOLDS:-0 1 2 3 4}"
read -ra GPUS <<< "${GPUS:-0 1 2 3}"

LR="${LR:-5e-4}"
BATCH_SIZE="${BATCH_SIZE:-4}"
EMA_RATE="${EMA_RATE:-0.98}"
EPOCH="${EPOCH:-20}"
INTERVAL_VALID="${INTERVAL_VALID:-5}"
PSEUDO_LABEL_THRESHOLD="${PSEUDO_LABEL_THRESHOLD:-0.75}"
DIFFICULTY_INTERVAL="${DIFFICULTY_INTERVAL:-10}"
INTENSITY="${INTENSITY:-0.1}"
SEG1="${SEG1:-0.3}"
SEG2="${SEG2:-0.1}"
MARGIN="${MARGIN:-0.1}"
MARGIN_MAX="${MARGIN_MAX:-0.1}"
LR_DECREASE_RATE="${LR_DECREASE_RATE:-0.9}"
LR_DECREASE_EPOCH="${LR_DECREASE_EPOCH:-1}"
SKIP_EMPTY_SLICES="${SKIP_EMPTY_SLICES:-False}"

SKIP_EXISTING="${SKIP_EXISTING:-0}"
DRY_RUN="${DRY_RUN:-0}"

tag_value() {
    local value="$1"
    echo "${value//./p}"
}

if [[ -z "${NOTE:-}" ]]; then
    NOTE="EMSC_bcd_s1_$(tag_value "$SEG1")_s2_$(tag_value "$SEG2")_m_$(tag_value "$MARGIN")_mm_$(tag_value "$MARGIN_MAX")_i_$(tag_value "$INTENSITY")_lr_${LR}_bs_${BATCH_SIZE}_ema_$(tag_value "$EMA_RATE")"
fi

NUM_GPUS=${#GPUS[@]}

if [[ ! -f "$MODEL_FILE" ]]; then
    echo "ERROR: model file not found: $MODEL_FILE" >&2
    exit 1
fi

if [[ "$NUM_GPUS" -eq 0 ]]; then
    echo "ERROR: GPUS is empty" >&2
    exit 1
fi

if [[ "${#TARGETS[@]}" -eq 0 || "${#FOLDS[@]}" -eq 0 ]]; then
    echo "ERROR: TARGETS or FOLDS is empty" >&2
    exit 1
fi

run_one() {
    local target="$1"
    local fold="$2"
    local gpu="$3"

    local fold_json="./kfold_splits/mms/kfold_${target}.json"
    local out_dir="logs_target/mms/${target}/${NOTE}/fold_${fold}"

    if [[ ! -f "$fold_json" ]]; then
        echo "[ERROR] $(date '+%F %T') missing fold json: $fold_json" >&2
        return 1
    fi

    if [[ "$SKIP_EXISTING" == "1" && -f "$out_dir/after_adaptation.pth.tar" ]]; then
        echo "[SKIP] $(date '+%F %T') target=$target fold=$fold note=$NOTE"
        return 0
    fi

    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY] target=$target fold=$fold gpu=$gpu note=$NOTE"
        return 0
    fi

    mkdir -p "$out_dir"
    echo "[START] $(date '+%F %T') target=$target fold=$fold gpu=$gpu note=$NOTE"

    "$PYTHON" method/mms/emsc.py \
        --target "$target" \
        --gpu "$gpu" \
        --model-file "$MODEL_FILE" \
        --fold-json "$fold_json" \
        --fold-id "$fold" \
        --note "$NOTE" \
        --lr "$LR" \
        --batch-size "$BATCH_SIZE" \
        --model-ema-rate "$EMA_RATE" \
        --epoch "$EPOCH" \
        --interval-valid "$INTERVAL_VALID" \
        --pseudo-label-threshold "$PSEUDO_LABEL_THRESHOLD" \
        --difficulty-interval "$DIFFICULTY_INTERVAL" \
        --intensity "$INTENSITY" \
        --seg-1 "$SEG1" \
        --seg-2 "$SEG2" \
        --margin "$MARGIN" \
        --margin-max "$MARGIN_MAX" \
        --lr-decrease-rate "$LR_DECREASE_RATE" \
        --lr-decrease-epoch "$LR_DECREASE_EPOCH" \
        --skip-empty-slices "$SKIP_EMPTY_SLICES" \
        > "$out_dir/stdout.log" 2>&1

    local rc=$?
    echo "[END]   $(date '+%F %T') rc=$rc target=$target fold=$fold gpu=$gpu note=$NOTE"
    return $rc
}

JOBS=()
for target in "${TARGETS[@]}"; do
    for fold in "${FOLDS[@]}"; do
        JOBS+=("${target}|${fold}")
    done
done

TOTAL=${#JOBS[@]}

echo "============================================================"
echo "EMSC B/C/D run"
echo "  targets             : ${TARGETS[*]}"
echo "  folds               : ${FOLDS[*]}"
echo "  gpus                : ${GPUS[*]}"
echo "  note                : $NOTE"
echo "  model file          : $MODEL_FILE"
echo "  lr                  : $LR"
echo "  batch-size          : $BATCH_SIZE"
echo "  ema-rate            : $EMA_RATE"
echo "  epoch               : $EPOCH"
echo "  interval-valid      : $INTERVAL_VALID"
echo "  difficulty-interval : $DIFFICULTY_INTERVAL"
echo "  intensity           : $INTENSITY"
echo "  seg-1               : $SEG1"
echo "  seg-2               : $SEG2"
echo "  margin              : $MARGIN"
echo "  margin-max          : $MARGIN_MAX"
echo "  total runs          : $TOTAL"
echo "============================================================"

for ((i = 0; i < TOTAL; i += NUM_GPUS)); do
    pids=()
    for ((j = 0; j < NUM_GPUS && i + j < TOTAL; j++)); do
        IFS='|' read -r target fold <<< "${JOBS[$((i + j))]}"
        gpu="${GPUS[$j]}"
        run_one "$target" "$fold" "$gpu" &
        pids+=("$!")
    done

    for pid in "${pids[@]}"; do
        wait "$pid" || echo "[WARN] job $pid failed" >&2
    done
done

echo
echo "All runs finished: targets=${TARGETS[*]}, folds=${FOLDS[*]}, note=${NOTE}"

if [[ "$DRY_RUN" == "1" ]]; then
    exit 0
fi

"$PYTHON" - "$NOTE" "${TARGETS[*]}" "${FOLDS[*]}" <<'PY'
import os
import re
import statistics
import sys

note = sys.argv[1]
targets = sys.argv[2].split()
folds = sys.argv[3].split()

root = os.path.join("logs_target", "mms")
summary_path = os.path.join(root, f"{note}_bcd_summary.tsv")
rows = []

for target in targets:
    scores = []
    for fold in folds:
        path = os.path.join(root, target, note, f"fold_{fold}", "result.txt")
        if not os.path.isfile(path):
            continue
        lines = open(path, "r", encoding="utf-8", errors="ignore").read().splitlines()
        tests = {}
        for line in lines:
            match = re.match(
                r"Teacher Test\s+(\d+)\s+Dice\b.*Mean \(LV,MYO,RV\):\s*([0-9.]+)",
                line,
            )
            if match:
                tests[int(match.group(1))] = float(match.group(2))
        if not tests:
            continue
        epoch = max(tests)
        scores.append((fold, epoch, tests[epoch]))

    if scores:
        values = [item[2] for item in scores]
        mean = statistics.mean(values)
        std = statistics.pstdev(values) if len(values) > 1 else 0.0
        rows.append((target, len(values), mean, std, scores))
    else:
        rows.append((target, 0, float("nan"), float("nan"), []))

with open(summary_path, "w", encoding="utf-8") as handle:
    handle.write("target\tfolds\tmean_test_dice\tstd_test_dice\tfold_results\n")
    for target, count, mean, std, scores in rows:
        detail = ";".join(f"fold{fold}:{value:.2f}@{epoch}" for fold, epoch, value in scores)
        mean_text = "" if mean != mean else f"{mean:.2f}"
        std_text = "" if std != std else f"{std:.2f}"
        handle.write(f"{target}\t{count}\t{mean_text}\t{std_text}\t{detail}\n")

print(f"Summary: {summary_path}")
print("target\tfolds\tmean_test_dice\tstd_test_dice")
for target, count, mean, std, _ in rows:
    mean_text = "" if mean != mean else f"{mean:.2f}"
    std_text = "" if std != std else f"{std:.2f}"
    print(f"{target}\t{count}\t{mean_text}\t{std_text}")
PY
