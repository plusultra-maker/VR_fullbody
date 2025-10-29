#!/bin/bash
# Quick test script for debug config

echo "=========================================="
echo "Starting Debug Training Test"
echo "=========================================="
echo ""
echo "Config: bedlam_dual_view_train_debug.py"
echo "GPU: 5"
echo "Epochs: 2"
echo "Batch size: 1"
echo ""
echo "=========================================="
echo ""

cd /home/boyang_intern/VR_fullbody

# Run training
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/bedlam_dual_view_train_debug.py \
    2>&1 | tee work_dirs/debug_test_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "=========================================="
echo "Training finished! Check logs above."
echo "=========================================="
