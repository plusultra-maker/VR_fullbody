#!/bin/bash
# 可视化脚本 V2 - 完全匹配训练流程

# 激活conda环境
source /home/boyang_intern/anaconda3/etc/profile.d/conda.sh
conda activate VR_egowholemocap

CHECKPOINT="work_dirs/bedlam_dual_view_train/20251025_164421/latest.pth"
CONFIG="configs/egofullbody/bedlam_dual_view_train.py"
OUTPUT_DIR="visualizations/predictions_v2"
GPU_ID=5

# 检查checkpoint
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Checkpoint不存在: $CHECKPOINT"
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo "Dual-View Pose Visualization V2"
echo "========================================"
echo "Checkpoint: $CHECKPOINT"
echo "Config:     $CONFIG"
echo "Output:     $OUTPUT_DIR"
echo "GPU:        cuda:${GPU_ID}"
echo ""

# Validation集合（5个样本）
echo "📊 Processing Validation set (5 samples)..."
python tools/visualize_predictions_v2.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --split val \
    --num_samples 5 \
    --output_dir "${OUTPUT_DIR}/val" \
    --device cuda:${GPU_ID} \
    --seed 42

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Validation失败！"
    exit 1
fi

echo ""
echo "✅ Validation完成！"
echo ""

# Training集合（5个样本）
echo "📊 Processing Training set (5 samples)..."
python tools/visualize_predictions_v2.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --split train \
    --num_samples 5 \
    --output_dir "${OUTPUT_DIR}/train" \
    --device cuda:${GPU_ID} \
    --seed 42

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ Training失败！"
    exit 1
fi

echo ""
echo "✅ Training完成！"
echo ""

# 显示结果
echo "========================================"
echo "📊 结果汇总"
echo "========================================"
echo ""
echo "输出文件："
echo "  Validation: ${OUTPUT_DIR}/val/val_predictions.pkl"
echo "  Training:   ${OUTPUT_DIR}/train/train_predictions.pkl"
echo ""
echo "PKL文件结构（每个样本）："
echo "  - sample_idx:              数据集索引"
echo "  - split:                   'val' or 'train'"
echo "  - pov_image_file:          POV图片路径"
echo "  - third_image_file:        Third图片路径"
echo "  - gt_smplx_params:         GT SMPLX参数 dict"
echo "  - pred_smplx_params:       预测SMPLX参数 dict"
echo "  - gt_joints_mo2cap2:       GT Mo2Cap2 joints (15, 3)"
echo "  - pred_joints_mo2cap2:     预测Mo2Cap2 joints (15, 3)"
echo "  - gt_joints_wholebody:     GT Wholebody joints (55, 3)"
echo "  - pred_joints_wholebody:   预测Wholebody joints (55, 3)"
echo ""
echo "加载示例："
echo "  import pickle"
echo "  with open('${OUTPUT_DIR}/val/val_predictions.pkl', 'rb') as f:"
echo "      results = pickle.load(f)"
echo "  sample = results[0]"
echo "  print(sample.keys())"
echo ""
echo "✅ 全部完成！"
