#!/bin/bash

# 可视化equidistant版本测试结果的脚本
# 
# 验证Equidistant投影模型是否正确计算joint投影

source ~/miniconda3/bin/activate VR_egowholemocap

echo "========================================"
echo "可视化 rp_full_seq_1000 equidistant 测试结果"
echo "========================================"

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/visualize_debug_samples.py \
  --pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_cropped_test_200_equidistant.pkl \
  --pov_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego_equidistant \
  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd_crop \
  --output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_equidistant_rp \
  --num_samples 20

echo ""
echo "✅ rp_full_seq_1000 可视化完成!"
echo "结果: /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_equidistant_rp/index.html"
echo ""

echo "========================================"
echo "可视化 new_test equidistant 测试结果"
echo "========================================"

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/visualize_debug_samples.py \
  --pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_new_test_200_equidistant.pkl \
  --pov_img_dir /home/boyang_intern/images/new_test/new_test_ego_equidistant \
  --third_img_dir /home/boyang_intern/images/new_test/new_test_3rd_crop \
  --output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_equidistant_new_test \
  --num_samples 10

echo ""
echo "✅ new_test 可视化完成!"
echo "结果: /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_equidistant_new_test/index.html"
echo ""
echo "验证项目:"
echo "  1. Ego view的关节投影是否与图像吻合（Equidistant模型）"
echo "  2. 与FOV模型相比，关节位置应该略微向内（小角度时差异~9%）"
echo "  3. 3rd view的关节投影应该保持正确（未改变）"
echo ""
echo "========================================="
echo "✅ 所有可视化完成!"
echo "========================================="
