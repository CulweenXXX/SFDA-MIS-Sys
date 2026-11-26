#!/usr/bin/env bash

export PYTHONPATH=.

# echo "========== CCRC =========="
# python method/abdomen/ccrc.py \
#     --source mr --target ct \
#     --gpu 2 --note CCRC_mr2ct \
#     --epoch 20 --interval-valid 5 --lr 5e-6 --model-ema-rate 0.98 --pseudo-label-threshold 0.75 &

# python method/abdomen/ccrc.py \
#     --source ct --target mr \
#     --gpu 3 --note CCRC_ct2mr \
#     --epoch 20 --interval-valid 5 --lr 5e-4 --model-ema-rate 0.98 --pseudo-label-threshold 0.75 &

# echo "========== MT =========="
# python method/abdomen/mt.py \
#     --source mr --target ct \
#     --gpu 0 --note MT_mr2ct \
#     --epoch 20 --interval-valid 1 --lr 5e-6 --model-ema-rate 0.98 &

# python method/abdomen/mt.py \
#     --source ct --target mr \
#     --gpu 1 --note MT_ct2mr \
#     --epoch 20 --interval-valid 1 --lr 5e-4 --model-ema-rate 0.98 &

# wait 

# echo "========== Tent =========="
# python method/abdomen/tent.py \
#     --source mr --target ct \
#     --gpu 0 --note Tent_mr2ct \
#     --epoch 5 --interval-valid 1 --lr 1e-5 --steps 1 &

# python method/abdomen/tent.py \
#     --source ct --target mr \
#     --gpu 1 --note Tent_ct2mr \
#     --epoch 5 --interval-valid 1 --lr 1e-4 --steps 1 &

# echo "========== IPLC =========="
# python method/abdomen/iplc.py \
#     --source mr --target ct \
#     --gpu 2 --note IPLC_mr2ct \
#     --epoch 20 --interval-valid 1 --lr 1e-5 &

# python method/abdomen/iplc.py \
#     --source ct --target mr \
#     --gpu 3 --note IPLC_ct2mr \
#     --epoch 20 --interval-valid 1 --lr 1e-5 &
# wait

echo "========== MeanPL SAM =========="
python method/abdomen/meanpl_sam.py \
    --source mr --target ct \
    --gpu 1 --note meanpl_sam_mr2ct \
    --epoch 20 --interval-valid 5 --lr 5e-4 --model-ema-rate 0.98 \
    --use-sam 1 --sam-loss-weight 0.05 --sample-times 3 --sam-warmup-epochs 0 \
    --ema-beta-mode loss --ema-beta-min 0.3 --ema-beta-max 0.7 \
    --ema-beta-warmup-epochs 0 --ema-beta-momentum 0.5 --pl-source mean &

python method/abdomen/meanpl_sam.py \
    --source ct --target mr \
    --gpu 0 --note meanpl_sam_ct2mr \
    --epoch 20 --interval-valid 5 --lr 5e-4 --model-ema-rate 0.98 \
    --use-sam 1 --sam-loss-weight 0.05 --sample-times 3 --sam-warmup-epochs 0 \
    --ema-beta-mode loss --ema-beta-min 0.3 --ema-beta-max 0.7 \
    --ema-beta-warmup-epochs 0 --ema-beta-momentum 0.5 --pl-source mean &

wait
