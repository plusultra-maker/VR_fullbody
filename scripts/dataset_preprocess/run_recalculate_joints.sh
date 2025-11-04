#!/bin/bash
# 从已有PKL重新计算关节位置（跳过bbox检测）

source ~/miniconda3/bin/activate VR_egowholemocap

# 重新计算关节
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/recalculate_joints_from_pkl.py \
  --input_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_part1.pkl \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_part1_updated.pkl \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models

echo "✅ Joint recalculation complete!"
echo "   Input: bedlam_dual_highbmi_part1.pkl"
echo "   Output: bedlam_dual_highbmi_part1_updated.pkl"
