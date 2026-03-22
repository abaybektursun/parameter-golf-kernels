#!/bin/bash
# Head-to-head: PR #315 baseline vs Batched Polar Express
# Exact same env vars as the PR #315 submission

set -e

# PR #315 exact environment variables
export NUM_LAYERS=11
export BIGRAM_VOCAB_SIZE=2048
export XSA_LAST_N=4
export EMA_ENABLED=1
export EMA_DECAY=0.997
export SWA_ENABLED=0
export ROPE_DIMS=16
export LN_SCALE=1
export LATE_QAT=1
export QAT_THRESHOLD=0.1
export MUON_WD=0.04
export ADAM_WD=0.04
export MATRIX_LR=0.025
export SCALAR_LR=0.025
export TIED_EMBED_LR=0.035
export MUON_MOMENTUM=0.99
export MUON_MOMENTUM_WARMUP_START=0.92
export MUON_MOMENTUM_WARMUP_STEPS=1500
export WARMDOWN_ITERS=3000
export ITERATIONS=9000
export MAX_WALLCLOCK_SECONDS=600
export EVAL_STRIDE=64

# Data paths (parameter-golf repo structure)
export DATA_PATH=/root/parameter-golf/data/datasets/fineweb10B_sp1024
export TOKENIZER_PATH=/root/parameter-golf/data/tokenizers/fineweb_1024_bpe.model

cd /root

echo "============================================"
echo "RUN 1: PR #315 BASELINE (individual NS)"
echo "============================================"
export RUN_ID=baseline_pr315
torchrun --standalone --nproc_per_node=8 train_gpt.py 2>&1 | tee /root/log_baseline.txt

echo ""
echo "============================================"
echo "RUN 2: BATCHED POLAR EXPRESS (ours)"
echo "============================================"
export RUN_ID=banked_polar_express
torchrun --standalone --nproc_per_node=8 train_gpt_banked.py 2>&1 | tee /root/log_banked.txt

echo ""
echo "============================================"
echo "COMPARISON"
echo "============================================"
echo "Baseline:"
grep "step:0/" /root/log_baseline.txt | tail -1
grep "stopping_early\|step:.*val_bpb" /root/log_baseline.txt | tail -1

echo "Banked PE:"
grep "step:0/" /root/log_banked.txt | tail -1
grep "stopping_early\|step:.*val_bpb" /root/log_banked.txt | tail -1
