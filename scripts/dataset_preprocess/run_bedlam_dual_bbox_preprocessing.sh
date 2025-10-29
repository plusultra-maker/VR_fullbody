#!/bin/bash
# BEDLAM双视角数据预处理快速启动脚本（含Bbox）

set -e  # 遇到错误立即退出

# 配置
POV_IMG_DIR="/home/boyang_intern/images/gendered_0_499/image_part1_0_499_pov"
THIRD_IMG_DIR="/home/boyang_intern/images/gendered_0_499/image_part1_0_499_3rd_flat"
SMPLX_DIR="/home/boyang_intern/images/gendered_0_499/image_part1_0_499_gt_npz"
SMPLX_MODEL_DIR="/home/boyang_intern/VR_fullbody/human_models/smplx"
OUTPUT_PKL="data/bedlam_dual/train_with_bbox.pkl"

# 检测器配置
CONF_THR=0.5
BBOX_RATIO=1.25

# 可视化选项
VISUALIZE=true
VIS_OUTPUT_DIR="./bbox_visualizations"

echo "=========================================="
echo "BEDLAM双视角数据预处理（含Bbox）"
echo "=========================================="

# 检查conda环境
if [[ "$CONDA_DEFAULT_ENV" != "VR_egowholemocap" ]]; then
    echo "❌ Error: Please activate VR_egowholemocap conda environment first"
    echo "   Run: conda activate VR_egowholemocap"
    exit 1
fi

# 检查目录存在
echo ""
echo "🔍 检查数据目录..."
if [ ! -d "$POV_IMG_DIR" ]; then
    echo "❌ Error: POV image directory not found: $POV_IMG_DIR"
    exit 1
fi
echo "   ✅ POV images: $POV_IMG_DIR"

if [ ! -d "$THIRD_IMG_DIR" ]; then
    echo "❌ Error: 3rd image directory not found: $THIRD_IMG_DIR"
    exit 1
fi
echo "   ✅ 3rd images: $THIRD_IMG_DIR"

if [ ! -d "$SMPLX_DIR" ]; then
    echo "❌ Error: SMPLX annotation directory not found: $SMPLX_DIR"
    exit 1
fi
echo "   ✅ SMPLX annotations: $SMPLX_DIR"

if [ ! -d "$SMPLX_MODEL_DIR" ]; then
    echo "❌ Error: SMPLX model directory not found: $SMPLX_MODEL_DIR"
    exit 1
fi
echo "   ✅ SMPLX models: $SMPLX_MODEL_DIR"

# 检查检测器权重
DET_CHECKPOINT="pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth"
if [ ! -f "$DET_CHECKPOINT" ]; then
    echo ""
    echo "⚠️  Warning: Detector checkpoint not found: $DET_CHECKPOINT"
    echo "   Downloading Faster R-CNN weights..."
    
    mkdir -p pretrained_models/mmdet
    cd pretrained_models/mmdet
    
    wget -q --show-progress \
        https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
    
    cd ../..
    echo "   ✅ Downloaded detector weights"
else
    echo "   ✅ Detector weights: $DET_CHECKPOINT"
fi

# 创建输出目录
mkdir -p "$(dirname $OUTPUT_PKL)"
if [ "$VISUALIZE" = true ]; then
    mkdir -p "$VIS_OUTPUT_DIR"
fi

# 运行预处理
echo ""
echo "=========================================="
echo "🚀 开始预处理..."
echo "=========================================="

VIS_ARGS=""
if [ "$VISUALIZE" = true ]; then
    VIS_ARGS="--visualize --vis_output_dir $VIS_OUTPUT_DIR"
fi

python scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
    --pov_img_dir "$POV_IMG_DIR" \
    --third_img_dir "$THIRD_IMG_DIR" \
    --smplx_dir "$SMPLX_DIR" \
    --smplx_model_dir "$SMPLX_MODEL_DIR" \
    --output_pkl "$OUTPUT_PKL" \
    --conf_thr $CONF_THR \
    --bbox_ratio $BBOX_RATIO \
    $VIS_ARGS

# 验证PKL文件
echo ""
echo "=========================================="
echo "🔍 验证PKL文件..."
echo "=========================================="

python scripts/dataset_preprocess/verify_bedlam_dual_with_bbox_pkl.py \
    --pkl_file "$OUTPUT_PKL" \
    --img_pov_dir "$POV_IMG_DIR" \
    --img_3rd_dir "$THIRD_IMG_DIR" \
    --visualize \
    --vis_output_dir "./bbox_verify_vis"

echo ""
echo "=========================================="
echo "✅ 完成!"
echo "=========================================="
echo "输出文件: $OUTPUT_PKL"
if [ "$VISUALIZE" = true ]; then
    echo "可视化目录: $VIS_OUTPUT_DIR"
    echo "验证可视化: ./bbox_verify_vis"
fi
echo ""
echo "下一步: 在训练配置中使用这个PKL文件"
