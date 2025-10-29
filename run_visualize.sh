#!/bin/bash
# 可视化模型预测结果（完全匹配训练代码的推理流程）
# 配置
CHECKPOINT="work_dirs/bedlam_dual_view_train/20251025_164421/latest.pth"
CONFIG="configs/egofullbody/bedlam_dual_view_train.py"
OUTPUT_DIR="visualizations/predictions"
GPU_ID=5  # 使用GPU 1，避免与训练冲突

# 检查checkpoint是否存在
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Checkpoint不存在: $CHECKPOINT"
    echo "请先训练模型或指定正确的checkpoint路径"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

echo "========================================"
echo "模型预测可视化和评估（匹配训练流程）"
echo "========================================"
echo "Checkpoint: $CHECKPOINT"
echo "Config: $CONFIG"
echo "Output: $OUTPUT_DIR"
echo "GPU: cuda:${GPU_ID}"
echo ""
echo "⚠️ 重要改进："
echo "  ✅ 使用model.forward_test()匹配验证流程"
echo "  ✅ FK自动计算（global_orient=0）"
echo "  ✅ 避免MMDataParallel（防止OOM）"
echo "  ✅ 保存统一PKL（便于可视化）"
echo ""

# 1. 先用小批量测试（避免OOM）
echo "🧪 测试运行 (10 samples, batch_size=2)..."
python tools/visualize_predictions.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --split val \
    --num_samples 10 \
    --output_dir "${OUTPUT_DIR}/test_val" \
    --batch_size 2 \
    --device cuda:${GPU_ID}

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ 测试运行失败！请检查错误信息"
    exit 1
fi

echo ""
echo "✅ 测试运行成功！"
echo ""

# 2. Validation集合（100个样本）
echo "📊 评估Validation集合 (100 samples)..."
python tools/visualize_predictions.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --split val \
    --num_samples 100 \
    --output_dir "${OUTPUT_DIR}/val_100" \
    --batch_size 4 \
    --device cuda:${GPU_ID}

echo ""
echo "✅ Validation集合完成！"
echo "   输出: ${OUTPUT_DIR}/val_100/"
echo ""

# 3. Training集合（100个样本）
echo "📊 评估Training集合 (100 samples)..."
python tools/visualize_predictions.py \
    --config "$CONFIG" \
    --checkpoint "$CHECKPOINT" \
    --split train \
    --num_samples 100 \
    --output_dir "${OUTPUT_DIR}/train_100" \
    --batch_size 4 \
    --device cuda:${GPU_ID}

echo ""
echo "✅ Training集合完成！"
echo "   输出: ${OUTPUT_DIR}/train_100/"
echo ""

# 4. 显示结果
echo "========================================"
echo "📊 评估结果汇总"
echo "========================================"
echo ""

if [ -f "${OUTPUT_DIR}/val_100/report_val.txt" ]; then
    echo "🔹 Validation集合:"
    cat "${OUTPUT_DIR}/val_100/report_val.txt"
    echo ""
fi

if [ -f "${OUTPUT_DIR}/train_100/report_train.txt" ]; then
    echo "🔹 Training集合:"
    cat "${OUTPUT_DIR}/train_100/report_train.txt"
    echo ""
fi

echo "========================================"
echo "✅ 全部完成！"
echo "========================================"
echo ""
echo "输出文件位置："
echo "  Validation: ${OUTPUT_DIR}/val_100/"
echo "  Training:   ${OUTPUT_DIR}/train_100/"
echo ""
echo "每个目录包含："
echo "  - val_predictions.pkl / train_predictions.pkl : 所有预测结果（统一PKL）"
echo "  - metrics_val.pkl / metrics_train.pkl         : 评估指标"
echo "  - report_val.txt / report_train.txt           : 文本报告"
echo ""
echo "PKL文件结构（每个样本）："
echo "  - sample_idx            : 样本索引"
echo "  - split                 : 'val' or 'train'"
echo "  - pov_image_file        : 第一视角图片路径"
echo "  - third_image_file      : 第三视角图片路径"
echo "  - gt_smplx_params       : GT SMPLX参数"
echo "  - pred_smplx_params     : 预测SMPLX参数"
echo "  - gt_joints_mo2cap2     : GT MoCap2 joints (15, 3)"
echo "  - pred_joints_mo2cap2   : 预测MoCap2 joints (15, 3)"
echo "  - gt_joints_wholebody   : GT Wholebody joints (55, 3)"
echo "  - pred_joints_wholebody : 预测Wholebody joints (55, 3)"
echo ""
echo "使用示例（可视化）："
echo "  import pickle"
echo "  with open('${OUTPUT_DIR}/val_100/val_predictions.pkl', 'rb') as f:"
echo "      samples = pickle.load(f)"
echo "  sample = samples[0]  # 第一个样本"
echo "  print(sample.keys())"
