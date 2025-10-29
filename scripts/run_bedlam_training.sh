#!/bin/bash

# ============================================
# BEDLAM数据预处理和训练一键脚本
# ============================================

set -e  # 遇到错误立即退出

echo "========================================"
echo "   BEDLAM自定义数据集训练流程"
echo "========================================"

# ============ 配置参数 ============
# 修改这些路径为你的实际路径
RAW_DATA_ROOT="/path/to/your/raw_data"           # 原始数据根目录
SMPLX_MODEL_DIR="human_models/smplx"             # SMPLX模型目录
OUTPUT_DATA_ROOT="data/my_bedlam_ego"            # 输出数据根目录
CONFIG_FILE="configs/egofullbody/my_bedlam_ego_train.py"
WORK_DIR="work_dirs/my_bedlam_ego_fisheye_vit"

# GPU配置
NUM_GPUS=1  # 使用的GPU数量
GPU_IDS="0"  # GPU IDs，多GPU用 "0,1,2,3"

# ============ 检查依赖 ============
echo ""
echo "📦 检查依赖..."

# 检查Python包
python -c "import torch; print(f'✅ PyTorch: {torch.__version__}')" || {
    echo "❌ PyTorch未安装"
    exit 1
}

python -c "import smplx; print('✅ SMPLX包已安装')" || {
    echo "⚠️  SMPLX包未安装，正在安装..."
    pip install smplx
}

# 检查SMPLX模型
if [ ! -d "$SMPLX_MODEL_DIR" ]; then
    echo "❌ SMPLX模型目录不存在: $SMPLX_MODEL_DIR"
    echo "   请从 https://smpl-x.is.tue.mpg.de/ 下载模型"
    exit 1
fi

if [ ! -f "$SMPLX_MODEL_DIR/SMPLX_NEUTRAL.npz" ]; then
    echo "❌ SMPLX_NEUTRAL.npz 未找到"
    echo "   请确保 $SMPLX_MODEL_DIR 包含SMPLX模型文件"
    exit 1
fi

echo "✅ 依赖检查完成"

# ============ 步骤1: 数据预处理 ============
echo ""
echo "========================================"
echo "步骤1: 预处理数据（生成PKL文件）"
echo "========================================"

# 创建输出目录
mkdir -p "$OUTPUT_DATA_ROOT/annotations"

# 处理训练集
if [ -d "$RAW_DATA_ROOT/train/images" ]; then
    echo ""
    echo "🔄 处理训练集..."
    python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
        --img_dir "$RAW_DATA_ROOT/train/images" \
        --smplx_dir "$RAW_DATA_ROOT/train/smplx_gt" \
        --smplx_model_dir "$SMPLX_MODEL_DIR" \
        --output_pkl "$OUTPUT_DATA_ROOT/annotations/train.pkl"
    echo "✅ 训练集处理完成"
else
    echo "⚠️  训练集目录不存在: $RAW_DATA_ROOT/train/images"
    echo "   请按照以下结构组织数据："
    echo "   $RAW_DATA_ROOT/"
    echo "   ├── train/"
    echo "   │   ├── images/      # 图片"
    echo "   │   └── smplx_gt/    # SMPLX标注"
    echo "   ├── val/"
    echo "   └── test/"
    exit 1
fi

# 处理验证集
if [ -d "$RAW_DATA_ROOT/val/images" ]; then
    echo ""
    echo "🔄 处理验证集..."
    python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
        --img_dir "$RAW_DATA_ROOT/val/images" \
        --smplx_dir "$RAW_DATA_ROOT/val/smplx_gt" \
        --smplx_model_dir "$SMPLX_MODEL_DIR" \
        --output_pkl "$OUTPUT_DATA_ROOT/annotations/val.pkl"
    echo "✅ 验证集处理完成"
fi

# 处理测试集
if [ -d "$RAW_DATA_ROOT/test/images" ]; then
    echo ""
    echo "🔄 处理测试集..."
    python scripts/dataset_preprocess/preprocess_my_bedlam_data.py \
        --img_dir "$RAW_DATA_ROOT/test/images" \
        --smplx_dir "$RAW_DATA_ROOT/test/smplx_gt" \
        --smplx_model_dir "$SMPLX_MODEL_DIR" \
        --output_pkl "$OUTPUT_DATA_ROOT/annotations/test.pkl"
    echo "✅ 测试集处理完成"
fi

# 创建图片软链接（避免复制大量数据）
echo ""
echo "🔗 创建图片软链接..."
ln -sfn "$RAW_DATA_ROOT/train/images" "$OUTPUT_DATA_ROOT/images"
echo "✅ 软链接创建完成"

# ============ 步骤2: 验证数据集 ============
echo ""
echo "========================================"
echo "步骤2: 验证数据集"
echo "========================================"

python -c "
import pickle
import os

pkl_path = '$OUTPUT_DATA_ROOT/annotations/train.pkl'
print(f'📂 检查PKL文件: {pkl_path}')

with open(pkl_path, 'rb') as f:
    data = pickle.load(f)

data_list = data['data_list']
print(f'✅ 训练样本数: {len(data_list)}')

# 检查第一个样本
sample = data_list[0]
print(f'✅ 样本字段: {list(sample.keys())}')
print(f'✅ 3D关节形状: {sample[\"mo2cap2_local_joints\"].shape}')

# 检查图片是否存在
img_path = os.path.join('$OUTPUT_DATA_ROOT/images', sample['img_path'])
if os.path.exists(img_path):
    print(f'✅ 图片存在: {img_path}')
else:
    print(f'❌ 图片不存在: {img_path}')
    exit(1)

print('✅ 数据集验证通过')
"

# ============ 步骤3: 训练模型 ============
echo ""
echo "========================================"
echo "步骤3: 开始训练"
echo "========================================"

# 选择训练方式
if [ "$NUM_GPUS" -eq 1 ]; then
    echo "🚀 使用单GPU训练 (GPU: $GPU_IDS)"
    CUDA_VISIBLE_DEVICES=$GPU_IDS python tools/train.py \
        "$CONFIG_FILE" \
        --work-dir "$WORK_DIR"
else
    echo "🚀 使用多GPU训练 ($NUM_GPUS GPUs)"
    CUDA_VISIBLE_DEVICES=$GPU_IDS bash tools/dist_train.sh \
        "$CONFIG_FILE" \
        "$NUM_GPUS" \
        --work-dir "$WORK_DIR"
fi

# ============ 步骤4: 评估模型 ============
echo ""
echo "========================================"
echo "步骤4: 评估最佳模型"
echo "========================================"

if [ -f "$WORK_DIR/best_mpjpe.pth" ]; then
    echo "📊 在测试集上评估..."
    CUDA_VISIBLE_DEVICES=$GPU_IDS python tools/test.py \
        "$CONFIG_FILE" \
        "$WORK_DIR/best_mpjpe.pth" \
        --eval mpjpe pa-mpjpe \
        --out "$WORK_DIR/test_results.pkl"
    
    echo "✅ 评估完成！结果保存在: $WORK_DIR/test_results.pkl"
else
    echo "⚠️  未找到最佳模型: $WORK_DIR/best_mpjpe.pth"
fi

# ============ 完成 ============
echo ""
echo "========================================"
echo "✅ 训练流程完成！"
echo "========================================"
echo ""
echo "📁 输出目录: $WORK_DIR"
echo "📊 查看日志: $WORK_DIR/*.log"
echo "💾 模型文件: $WORK_DIR/best_mpjpe.pth"
echo ""
echo "🎉 恭喜！你可以使用训练好的模型进行推理了"
echo ""
