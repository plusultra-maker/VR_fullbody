#!/bin/bash

# 全量转换 FOV 投影图像到 Equidistant 投影
# 转换两个数据集：
# 1. highbmi_5000 数据集 ego view
# 2. rp_full_seq_1000 数据集 ego view

set -e

source ~/miniconda3/bin/activate VR_egowholemocap

PYTHON_SCRIPT="/home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/convert_fov_to_equidistant.py"
JPG_QUALITY=97
NUM_WORKERS=16

echo "============================================================"
echo "FOV to Equidistant Projection Conversion - Full Batch"
echo "============================================================"
echo ""
echo "Configuration:"
echo "  JPG Quality: $JPG_QUALITY"
echo "  Workers: $NUM_WORKERS"
echo ""

# ============================================================
# Dataset 1: RP Full Seq 1000 - Ego View
# ============================================================
echo "[1/2] Converting rp_full_seq_1000 ego view images..."
echo "========================================================"

INPUT_DIR_1="/home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego"
OUTPUT_DIR_1="/home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego_equidistant"

START_TIME_1=$(date +%s)

python $PYTHON_SCRIPT \
  --input_dir "$INPUT_DIR_1" \
  --output_dir "$OUTPUT_DIR_1" \
  --num_workers $NUM_WORKERS \
  --jpg_quality $JPG_QUALITY

END_TIME_1=$(date +%s)
ELAPSED_1=$((END_TIME_1 - START_TIME_1))

echo ""
echo "✅ Dataset 1 conversion complete!"
echo "   Time: ${ELAPSED_1}s ($(printf '%02d:%02d:%02d\n' $((ELAPSED_1/3600)) $((ELAPSED_1%3600/60)) $((ELAPSED_1%60))))"
echo "   Output: $OUTPUT_DIR_1"
echo ""

# ============================================================
# Dataset 2: HighBMI 5000 - Ego View
# ============================================================
echo "[2/2] Converting highbmi_5000 ego view images..."
echo "========================================================"

INPUT_DIR_2="/home/boyang_intern/images/highbmi_5000/highbmi_image_ego"
OUTPUT_DIR_2="/home/boyang_intern/images/highbmi_5000/highbmi_image_ego_equidistant"

START_TIME_2=$(date +%s)

python $PYTHON_SCRIPT \
  --input_dir "$INPUT_DIR_2" \
  --output_dir "$OUTPUT_DIR_2" \
  --num_workers $NUM_WORKERS \
  --jpg_quality $JPG_QUALITY

END_TIME_2=$(date +%s)
ELAPSED_2=$((END_TIME_2 - START_TIME_2))

echo ""
echo "✅ Dataset 2 conversion complete!"
echo "   Time: ${ELAPSED_2}s ($(printf '%02d:%02d:%02d\n' $((ELAPSED_2/3600)) $((ELAPSED_2%3600/60)) $((ELAPSED_2%60))))"
echo "   Output: $OUTPUT_DIR_2"
echo ""

# ============================================================
# Summary
# ============================================================
TOTAL_ELAPSED=$((ELAPSED_1 + ELAPSED_2))

echo "============================================================"
echo "✅ All conversions complete!"
echo "============================================================"
echo ""
echo "Summary:"
echo "  Dataset 1 (rp_full_seq_1000): ${ELAPSED_1}s"
echo "  Dataset 2 (highbmi_5000):     ${ELAPSED_2}s"
echo "  Total time:                   ${TOTAL_ELAPSED}s ($(printf '%02d:%02d:%02d\n' $((TOTAL_ELAPSED/3600)) $((TOTAL_ELAPSED%3600/60)) $((TOTAL_ELAPSED%60))))"
echo ""
echo "Output directories:"
echo "  1. $OUTPUT_DIR_1"
echo "  2. $OUTPUT_DIR_2"
echo ""
echo "Next steps:"
echo "  1. 验证转换效果（可视化验证）"
echo "  2. 更新预处理脚本使用 Equidistant 投影"
echo "  3. 重新运行预处理管道"
echo ""
