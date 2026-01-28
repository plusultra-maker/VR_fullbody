#!/bin/bash

# 训练脚本：Equidistant 模型（Debug 模式）
# 使用 train_debug.pkl (3000 samples) 进行快速测试

# ⚠️ 注意：请先手动激活 conda 环境
# source ~/miniconda3/bin/activate VR_egowholemocap

CONFIG="/home/boyang_intern/VR_fullbody/configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py"
WORK_DIR="/home/boyang_intern/VR_fullbody/work_dirs/bedlam_equidistant_debug"

# GPU设置
export CUDA_VISIBLE_DEVICES=0

echo "================================================================================"
echo "🚀 Starting Training: Equidistant Model (Debug Mode)"
echo "================================================================================"
echo "Config: $CONFIG"
echo "Work Dir: $WORK_DIR"
echo "Dataset: train_debug.pkl (3000 samples, ~93 iterations/epoch @ batch_size=32)"
echo ""

# 训练
python tools/train.py \
    $CONFIG \
    --work-dir $WORK_DIR \
    --seed 42 \
    --deterministic

echo ""
echo "================================================================================"
echo "✅ Training Complete"
echo "================================================================================"
