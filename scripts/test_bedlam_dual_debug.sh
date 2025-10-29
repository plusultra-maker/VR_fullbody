#!/bin/bash
#
# BEDLAM Dual View Debug Training Script
# 快速测试训练流程（~2-10分钟完成）
#

GPU_ID=${1:-5}

echo "=========================================="
echo "BEDLAM Dual View DEBUG Training"
echo "=========================================="
echo "GPU:        $GPU_ID"
echo "Config:     configs/egofullbody/bedlam_dual_view_train_debug.py"
echo "Work dir:   work_dirs/bedlam_dual_view_debug"
echo "Epochs:     2 (debug)"
echo "Batch size: 2"
echo "=========================================="
echo ""

# Check if config exists
if [ ! -f "configs/egofullbody/bedlam_dual_view_train_debug.py" ]; then
    echo "❌ ERROR: Debug config not found!"
    exit 1
fi

# Check if data exists
if [ ! -f "data/bedlam_dual/annotations/val.pkl" ]; then
    echo "❌ ERROR: Validation data not found!"
    echo "   Expected: data/bedlam_dual/annotations/val.pkl"
    exit 1
fi

echo "🚀 Starting debug training..."
echo ""
echo "This will:"
echo "  1. Load dual-view ViT backbones with pretrained weights"
echo "  2. Train for 2 epochs on small dataset"
echo "  3. Test epoch-end evaluation (MPJPE, PA-MPJPE)"
echo "  4. Save checkpoints and TensorBoard logs"
echo ""
echo "Expected time: 2-10 minutes"
echo ""

# Run training
CUDA_VISIBLE_DEVICES=$GPU_ID python tools/train.py \
    configs/egofullbody/bedlam_dual_view_train_debug.py \
    --work-dir work_dirs/bedlam_dual_view_debug

# Check result
if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Debug training completed successfully!"
    echo "=========================================="
    echo ""
    echo "Check results:"
    echo "  - Logs: work_dirs/bedlam_dual_view_debug/*.log"
    echo "  - Checkpoints: work_dirs/bedlam_dual_view_debug/*.pth"
    echo "  - TensorBoard: tensorboard --logdir work_dirs/bedlam_dual_view_debug"
    echo ""
    echo "Next step: Run full training with bedlam_dual_view_train.py"
    echo ""
else
    echo ""
    echo "=========================================="
    echo "❌ Debug training failed!"
    echo "=========================================="
    echo ""
    echo "Check logs for errors:"
    echo "  cat work_dirs/bedlam_dual_view_debug/*.log"
    echo ""
fi
