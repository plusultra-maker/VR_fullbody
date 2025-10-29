#!/bin/bash
# 批量为BEDLAM dual-view PKL文件添加bbox

set -e  # 遇到错误立即退出

PYTHON_BIN="/home/boyang_intern/miniconda3/envs/VR_egowholemocap/bin/python"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ADD_BBOX_SCRIPT="$SCRIPT_DIR/add_bbox_to_existing_pkl.py"

echo "============================================"
echo "BEDLAM Dual-View Bbox批处理脚本"
echo "============================================"
echo "Python: $PYTHON_BIN"
echo "项目根目录: $PROJECT_ROOT"
echo ""

cd "$PROJECT_ROOT"

# 处理train.pkl
echo "[1/3] 处理 train.pkl (25032条数据)..."
$PYTHON_BIN "$ADD_BBOX_SCRIPT" \
    --input_pkl data/bedlam_dual/annotations/train.pkl \
    --output_pkl data/bedlam_dual/annotations/train_with_bbox.pkl \
    --img_root data/bedlam_dual \
    --gpu_id 0 \
    --save_interval 1000 \
    --resume

echo ""
echo "✅ train.pkl 完成"
echo ""

# 处理val.pkl
echo "[2/3] 处理 val.pkl (3129条数据)..."
$PYTHON_BIN "$ADD_BBOX_SCRIPT" \
    --input_pkl data/bedlam_dual/annotations/val.pkl \
    --output_pkl data/bedlam_dual/annotations/val_with_bbox.pkl \
    --img_root data/bedlam_dual \
    --gpu_id 0 \
    --save_interval 500 \
    --resume

echo ""
echo "✅ val.pkl 完成"
echo ""

# 处理test.pkl
echo "[3/3] 处理 test.pkl (3130条数据)..."
$PYTHON_BIN "$ADD_BBOX_SCRIPT" \
    --input_pkl data/bedlam_dual/annotations/test.pkl \
    --output_pkl data/bedlam_dual/annotations/test_with_bbox.pkl \
    --img_root data/bedlam_dual \
    --gpu_id 0 \
    --save_interval 500 \
    --resume

echo ""
echo "✅ test.pkl 完成"
echo ""

echo "============================================"
echo "所有PKL文件处理完成！"
echo "============================================"
echo ""
echo "生成的文件:"
echo "  - data/bedlam_dual/annotations/train_with_bbox.pkl"
echo "  - data/bedlam_dual/annotations/val_with_bbox.pkl"
echo "  - data/bedlam_dual/annotations/test_with_bbox.pkl"
echo ""
echo "下一步: 将这些文件重命名为原始名称"
echo "  mv data/bedlam_dual/annotations/train_with_bbox.pkl data/bedlam_dual/annotations/train.pkl"
echo "  mv data/bedlam_dual/annotations/val_with_bbox.pkl data/bedlam_dual/annotations/val.pkl"
echo "  mv data/bedlam_dual/annotations/test_with_bbox.pkl data/bedlam_dual/annotations/test.pkl"
