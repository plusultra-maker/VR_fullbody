#!/bin/bash
# 从合并分割后的 dual-view 数据集中提取 fullseq 部分

# 设置路径
SUBSET_PKL="/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_cropped_equidistant_0123.pkl"
SPLIT_DIR="/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/"

echo "🚀 开始提取 fullseq 子集..."
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/extract_subset_from_split.py \
    --subset_pkl "$SUBSET_PKL" \
    --split_dir "$SPLIT_DIR" \
    --suffix "_fullseq"

echo "✨ 任务完成！"
