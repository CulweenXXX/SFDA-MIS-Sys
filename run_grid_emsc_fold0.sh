#!/usr/bin/env bash
# EMSC grid search on MMS target D, fold 0 only.
#
# Fixed:
#   lr=5e-4, batch-size=4, ema-rate=0.98, difficulty-interval=10
#
# Grid:
#   seg-1  x seg-2  x margin
#
# Runs 4 configs at a time on GPUs 0-3.
# Each config gets a unique note, so result/loss/stdout do not collide.
#
# Examples:
#   bash run_grid_emsc_fold0.sh
#   DRY_RUN=1 bash run_grid_emsc_fold0.sh
#   SKIP_EXISTING=1 bash run_grid_emsc_fold0.sh
#   INTERVAL_VALID=1 INTENSITY=0.01 bash run_grid_emsc_fold0.sh

set -uo pipefail

cd "$(dirname "$0")"
export PYTHONPATH=.

TARGET="${TARGET:-D}"
FOLD_ID="${FOLD_ID:-0}"
NOTE_PREFIX="${NOTE_PREFIX:-EMSC_grid_f0}"
MODEL_FILE="${MODEL_FILE:-logs_train/mms/A/source_model_mms.tar}"
FOLD_JSON="${FOLD_JSON:-./kfold_splits/mms/kfold_${TARGET}.json}"

LR="${LR:-5e-4}"
BATCH_SIZE="${BATCH_SIZE:-4}"
EMA_RATE="${EMA_RATE:-0.98}"
EPOCH="${EPOCH:-20}"
DIFFICULTY_INTERVAL="${DIFFICULTY_INTERVAL:-10}"
INTERVAL_VALID="${INTERVAL_VALID:-5}"
INTENSITY="${INTENSITY:-0.1}"
PSEUDO_THRESHOLD="${PSEUDO_THRESHOLD:-0.75}"
LR_DECREASE_RATE="${LR_DECREASE_RATE:-0.9}"
LR_DECREASE_EPOCH="${LR_DECREASE_EPOCH:-1}"
SKIP_EMPTY_SLICES="${SKIP_EMPTY_SLICES:-False}"

SKIP_EXISTING="${SKIP_EXISTING:-0}"
DRY_RUN="${DRY_RUN:-0}"

# Grid values. Edit these arrays if you want a different search space.
SEG1S=(0.1 0.3 0.5)
SEG2S=(0.1 0.3 0.5)
MARGINS=(0.05 0.1 0.2)

GPUS=(0 1 2 3)
NUM_GPUS=${#GPUS[@]}

tag_value() {
    local value="$1"
    echo "${value//./p}"
}

run_one() {
    local gpu="$1"
    local seg1="$2"
    local seg2="$3"
    local margin="$4"

    local tag="s1_$(tag_value "$seg1")_s2_$(tag_value "$seg2")_m_$(tag_value "$margin")"
    local note="${NOTE_PREFIX}_${tag}"
    local out_dir="logs_target/mms/${TARGET}/${note}/fold_${FOLD_ID}"

    mkdir -p "$out_dir"

    if [[ "$SKIP_EXISTING" == "1" && -f "$out_dir/after_adaptation.pth.tar" ]]; then
        echo "[SKIP] $(date '+%F %T') note=$note (already finished)"
        return 0
    fi

    echo "[START] $(date '+%F %T') gpu=$gpu note=$note seg1=$seg1 seg2=$seg2 margin=$margin"

    if [[ "$DRY_RUN" == "1" ]]; then
        echo "[DRY] python method/mms/emsc.py --target $TARGET --gpu $gpu --note $note --seg-1 $seg1 --seg-2 $seg2 --margin $margin"
        return 0
    fi

    python method/mms/emsc.py \
        --target "$TARGET" \
        --gpu "$gpu" \
        --model-file "$MODEL_FILE" \
        --fold-json "$FOLD_JSON" \
        --fold-id "$FOLD_ID" \
        --note "$note" \
        --lr "$LR" \
        --batch-size "$BATCH_SIZE" \
        --model-ema-rate "$EMA_RATE" \
        --epoch "$EPOCH" \
        --interval-valid "$INTERVAL_VALID" \
        --pseudo-label-threshold "$PSEUDO_THRESHOLD" \
        --intensity "$INTENSITY" \
        --seg-1 "$seg1" \
        --seg-2 "$seg2" \
        --margin "$margin" \
        --difficulty-interval "$DIFFICULTY_INTERVAL" \
        --lr-decrease-rate "$LR_DECREASE_RATE" \
        --lr-decrease-epoch "$LR_DECREASE_EPOCH" \
        --skip-empty-slices "$SKIP_EMPTY_SLICES" \
        > "$out_dir/stdout.log" 2>&1

    local rc=$?
    echo "[END]   $(date '+%F %T') rc=$rc gpu=$gpu note=$note"
    return $rc
}

CONFIGS=()
for seg1 in "${SEG1S[@]}"; do
    for seg2 in "${SEG2S[@]}"; do
        for margin in "${MARGINS[@]}"; do
            CONFIGS+=("${seg1}|${seg2}|${margin}")
        done
    done
done

TOTAL=${#CONFIGS[@]}

echo "============================================================"
echo "EMSC grid search"
echo "  target              : $TARGET"
echo "  fold                : $FOLD_ID"
echo "  note prefix         : $NOTE_PREFIX"
echo "  model file          : $MODEL_FILE"
echo "  lr                  : $LR"
echo "  batch-size          : $BATCH_SIZE"
echo "  ema-rate            : $EMA_RATE"
echo "  epoch               : $EPOCH"
echo "  difficulty-interval : $DIFFICULTY_INTERVAL"
echo "  interval-valid      : $INTERVAL_VALID"
echo "  intensity           : $INTENSITY"
echo "  seg-1               : ${SEG1S[*]}"
echo "  seg-2               : ${SEG2S[*]}"
echo "  margin              : ${MARGINS[*]}"
echo "  configs             : $TOTAL"
echo "  gpus                : ${GPUS[*]}"
echo "============================================================"

for ((i = 0; i < TOTAL; i += NUM_GPUS)); do
    pids=()
    for ((j = 0; j < NUM_GPUS && i + j < TOTAL; j++)); do
        IFS='|' read -r seg1 seg2 margin <<< "${CONFIGS[$((i + j))]}"
        gpu="${GPUS[$j]}"
        run_one "$gpu" "$seg1" "$seg2" "$margin" &
        pids+=("$!")
    done

    for pid in "${pids[@]}"; do
        wait "$pid" || echo "[WARN] job $pid failed" >&2
    done
done

echo
echo "Grid finished."
echo "Results: logs_target/mms/${TARGET}/${NOTE_PREFIX}_*/fold_${FOLD_ID}/result.txt"

python - "$TARGET" "$NOTE_PREFIX" "$FOLD_ID" <<'PY'
import glob
import os
import re
import sys

target, prefix, fold_id = sys.argv[1], sys.argv[2], sys.argv[3]
root = os.path.join("logs_target", "mms", target)
pattern = os.path.join(root, prefix + "_*", f"fold_{fold_id}", "result.txt")
paths = sorted(glob.glob(pattern))


def get_arg(header, name):
    match = re.search(rf"--{re.escape(name)}\s+(\S+)", header)
    return match.group(1) if match else ""


rows = []
for path in paths:
    note = os.path.basename(os.path.dirname(os.path.dirname(path)))
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            lines = handle.readlines()
    except OSError:
        continue

    if not lines:
        continue

    header = lines[0]
    seg1 = get_arg(header, "seg-1")
    seg2 = get_arg(header, "seg-2")
    margin = get_arg(header, "margin")

    best_val = -1.0
    best_epoch = -1
    test_at_best = float("nan")

    for line in lines:
        match = re.match(
            r"Teacher Val\s+(\d+)\s+Dice\b.*Mean \(LV,MYO,RV\):\s*([0-9.]+)",
            line,
        )
        if match:
            epoch = int(match.group(1))
            value = float(match.group(2))
            if value > best_val:
                best_val = value
                best_epoch = epoch

    if best_epoch >= 0:
        test_pattern = re.compile(
            rf"Teacher Test\s+{best_epoch}\s+Dice\b.*Mean \(LV,MYO,RV\):\s*([0-9.]+)"
        )
        for line in lines:
            match = test_pattern.match(line)
            if match:
                test_at_best = float(match.group(1))
                break

    rows.append(
        {
            "note": note,
            "seg1": seg1,
            "seg2": seg2,
            "margin": margin,
            "best_val": best_val,
            "best_epoch": best_epoch,
            "test_at_best": test_at_best,
        }
    )

rows.sort(key=lambda row: (-row["best_val"], row["note"]))

summary_path = os.path.join(root, f"{prefix}_summary.tsv")
with open(summary_path, "w", encoding="utf-8") as handle:
    handle.write("best_val_dice\tbest_epoch\ttest_at_best\tseg1\tseg2\tmargin\tnote\n")
    for row in rows:
        test = "" if row["test_at_best"] != row["test_at_best"] else f"{row['test_at_best']:.2f}"
        handle.write(
            f"{row['best_val']:.2f}\t{row['best_epoch']}\t{test}\t"
            f"{row['seg1']}\t{row['seg2']}\t{row['margin']}\t{row['note']}\n"
        )

print(f"Summary: {summary_path}")
print("Top 10 by best val Dice:")
print("best_val\tbest_ep\ttest@best\tseg1\tseg2\tmargin\tnote")
for row in rows[:10]:
    test = "" if row["test_at_best"] != row["test_at_best"] else f"{row['test_at_best']:.2f}"
    print(
        f"{row['best_val']:.2f}\t{row['best_epoch']}\t{test}\t"
        f"{row['seg1']}\t{row['seg2']}\t{row['margin']}\t{row['note']}"
    )
PY
