#!/usr/bin/env bash
# DDFP reproduction: Data-dependent Frequency Prompt for Source-Free Domain Adaptation.
#
# Settings follow the original DDFP paper / implementation:
#   - BN pre-adaptation: E_W=10 forward epochs, rho=0.1 (paper Sec. 3.3).
#   - Data-dependent frequency prompt: pmt_type=Data, pmt_size=256, alpha=0.8.
#   - Style-related layer fine-tuning: train_type=LSET1.
#   - Pseudo-label filtering: wcls=40 for all classes, wglo=0.4, theta=0.2.
#   - Optimizer: Adam, lr=1e-3, weight_decay=5e-4; 5 epochs (paper Sec. 4.1.3).
#
# Loss weights:
#   The official configs use fixed w1(BNS)=4, w2(pseu)=0.1, w3(ent)=10, which are
#   the values obtained for their ResNet50 backbone. The paper (Sec. 4.6.5) states
#   that the weights are chosen by rescaling L_BNS : L_pseu : L_ent to about
#   1 : 0.01 : 0.1 using the losses at the 0-th iteration. Because the BN loss
#   magnitude depends strongly on the backbone, we follow that paper procedure:
#   --auto-loss-weights 1 computes the weights at iteration 0 with the paper ratio.
#   The official fixed values are kept below as fallback (used only if auto is disabled).
#
# Usage: bash run_ddfp.sh

cd "$(dirname "$0")"
export PYTHONPATH=.

# ct -> mr
python method/mmwhs/ddfp.py \
    --source ct --target mr \
    --gpu 3 --note DDFP_ct2mr \
    --epoch 5 --interval-valid 1 \
    --lr 1e-3 --lr-decrease-epoch 2 --lr-decrease-rate 0.8 \
    --pre-epochs 10 --bn-momentum 0.1 --alpha 0.8 \
    --auto-loss-weights 1 --loss-ratio-bns 1 --loss-ratio-pseu 0.01 --loss-ratio-ent 0.1 \
    --w1 4 --w2 0.1 --w3 10 \
    --wcls 40 40 40 40 40 --wglo 0.4 --theta 0.2 \
    --pmt-type Data --pmt-size 256 --ddfp-train-type LSET1 &

# mr -> ct
python method/mmwhs/ddfp.py \
    --source mr --target ct \
    --gpu 2 --note DDFP_mr2ct \
    --epoch 5 --interval-valid 1 \
    --lr 1e-3 --lr-decrease-epoch 2 --lr-decrease-rate 0.8 \
    --pre-epochs 10 --bn-momentum 0.1 --alpha 0.8 \
    --auto-loss-weights 1 --loss-ratio-bns 1 --loss-ratio-pseu 0.01 --loss-ratio-ent 0.1 \
    --w1 4 --w2 0.1 --w3 10 \
    --wcls 40 40 40 40 40 --wglo 0.4 --theta 0.2 \
    --pmt-type Data --pmt-size 256 --ddfp-train-type LSET1 &

wait
