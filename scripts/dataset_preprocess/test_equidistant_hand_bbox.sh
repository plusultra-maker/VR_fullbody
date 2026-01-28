#!/bin/bash

# 测试Equidistant Hand BBox功能
# 使用highbmi_5000数据集的一小部分进行测试

set -e

# Conda环境路径
CONDA_ENV="VR_egowholemocap"
PYTHON="conda run -n $CONDA_ENV python"

# 数据路径 (从run_bedlam_dual_preprocess_cropped_equidistant.sh中提取)
POV_IMG_DIR="/home/boyang_intern/images/highbmi_5000/highbmi_image_ego_equidistant"
THIRD_IMG_DIR="/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd_crop"
NPZ_DIR="/home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz"
CSV_PATH="/home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv"
SMPLX_MODEL_DIR="/home/boyang_intern/VR_fullbody/human_models"

# 输出路径
OUTPUT_PKL="datasets/bedlam_test_equidistant_hand_bbox.pkl"
VIS_DIR="vis_test_equidistant_hand_bbox"

# 检查路径
echo "=== Checking data paths ==="
if [ ! -d "$POV_IMG_DIR" ]; then
    echo "Error: POV image directory not found: $POV_IMG_DIR"
    exit 1
fi

if [ ! -d "$THIRD_IMG_DIR" ]; then
    echo "Error: 3rd view image directory not found: $THIRD_IMG_DIR"
    exit 1
fi

if [ ! -d "$NPZ_DIR" ]; then
    echo "Error: NPZ directory not found: $NPZ_DIR"
    exit 1
fi

if [ ! -f "$CSV_PATH" ]; then
    echo "Error: CSV file not found: $CSV_PATH"
    exit 1
fi

echo "✅ All data paths found"

# 运行预处理 - 只处理50个样本用于测试
echo ""
echo "=== Running preprocessing (50 samples) ==="
$PYTHON scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py \
    --pov_img_dir "$POV_IMG_DIR" \
    --third_img_dir "$THIRD_IMG_DIR" \
    --smplx_dir "$NPZ_DIR" \
    --smplx_model_dir "$SMPLX_MODEL_DIR" \
    --csv_path "$CSV_PATH" \
    --output_pkl "$OUTPUT_PKL" \
    --vis_output_dir "$VIS_DIR" \
    --use_cropped_3rd \
    --hand_bbox_ratio 1.4 \
    --bbox_ratio 1.25 \
    --max_samples 50 \
    --visualize \
    --batch_size 16

echo ""
echo "✅ Preprocessing complete!"
echo "Output PKL: $OUTPUT_PKL"
echo "Visualizations: $VIS_DIR"

# 运行可视化检查工具
echo ""
echo "=== Running visualization check ==="
$PYTHON scripts/dataset_preprocess/visualize_equidistant_hand_bbox.py \
    --pkl "$OUTPUT_PKL" \
    --pov_img_dir "$POV_IMG_DIR" \
    --third_img_dir "$THIRD_IMG_DIR" \
    --output_dir "check_equidistant_hand_bbox" \
    --num_samples 10

echo ""
echo "=== Test Complete ==="
echo "Check results in: check_equidistant_hand_bbox/index.html"
echo ""
echo "验证内容："
echo "  1. Gender字段 - 是否正确记录"
echo "  2. BBox归一化 - 3rd view的human和hand bbox是否在[0,1]范围"
echo "  3. Equidistant Hand BBox - theta/phi坐标是否合理，球面bbox绘制是否正确"
echo "  4. Visibility - sample_ratio=1.0, dist_thresh_2d=12的效果"
echo "  5. Hand Crop - Equidistant crop是否正确提取手部区域"
echo ""
