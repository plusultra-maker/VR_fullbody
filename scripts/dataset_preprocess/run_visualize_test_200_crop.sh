#!/bin/bash

# 可视化crop版本测试结果的脚本
# 
# 使用visualize_debug_samples.py可视化200个测试样本的结果
# ⭐ 包含Hand Visibility信息的显示

source ~/miniconda3/bin/activate VR_egowholemocap

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/visualize_debug_samples.py \
  --pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_cropped_test_200_method_b.pkl \
  --pov_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego \
  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd_crop \
  --output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_200_crop_method_b_final \
  --num_samples 200

echo "Visualization complete!"
echo "Results: /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_200_crop_method_b_final/index.html"
