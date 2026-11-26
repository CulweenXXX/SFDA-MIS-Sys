#!/usr/bin/env bash
# DDFP on the abdominal dataset (CT <-> MR), reproduction of:
#   DDFP: Data-dependent Frequency Prompt for Source-Free Domain Adaptation.
#
# Settings follow the DDFP paper / official implementation:
#   - BN pre-adaptation: E_W=10 forward epochs, rho=0.1 (paper Sec. 3.3).
#   - Data-dependent frequency prompt: pmt_type=Data, pmt_size=256, alpha=0.8.
#   - Style-related layer fine-tuning: train_type=LSET1.
#   - Pseudo-label filtering: wcls=40 for all classes, wglo=0.4, theta=0.2.
#   - Optimizer: Adam, lr=5e-4 (abdominal dataset), weight_decay=5e-4; 5 epochs.
#
# Loss weights:
#   The paper (Sec. 4.6.5) rescales L_BNS : L_pseu : L_ent to about 1 : 0.01 : 0.1
#   using the losses at the 0-th iteration. We follow that procedure with
#   --auto-loss-weights 1. The official fixed DeepLab weights for the abdomen are
#   kept as fallback: CT->MR w1=1, w2=1, w3=10; MR->CT w1=0.02, w2=1, w3=10.
#
# Usage: bash run_ddfp_abdomen.sh

cd "$(dirname "$0")"
export PYTHONPATH=.

# ct -> mr
python method/abdomen/ddfp.py \
    --source ct --target mr \
    --gpu 3 --note DDFP_ct2mr \
    --epoch 5 --interval-valid 1 \
    --lr 5e-4 --lr-decrease-epoch 2 --lr-decrease-rate 0.8 \
    --pre-epochs 10 --bn-momentum 0.1 --alpha 0.8 \
    --auto-loss-weights 1 --loss-ratio-bns 1 --loss-ratio-pseu 0.01 --loss-ratio-ent 0.1 \
    --w1 1 --w2 1 --w3 10 \
    --wcls 40 40 40 40 40 --wglo 0.4 --theta 0.2 \
    --pmt-type Data --pmt-size 256 --ddfp-train-type LSET1 &

# mr -> ct
python method/abdomen/ddfp.py \
    --source mr --target ct \
    --gpu 2 --note DDFP_mr2ct \
    --epoch 5 --interval-valid 1 \
    --lr 5e-4 --lr-decrease-epoch 2 --lr-decrease-rate 0.8 \
    --pre-epochs 10 --bn-momentum 0.1 --alpha 0.8 \
    --auto-loss-weights 1 --loss-ratio-bns 1 --loss-ratio-pseu 0.01 --loss-ratio-ent 0.1 \
    --w1 0.02 --w2 1 --w3 10 \
    --wcls 40 40 40 40 40 --wglo 0.4 --theta 0.2 \
    --pmt-type Data --pmt-size 256 --ddfp-train-type LSET1 &

wait
