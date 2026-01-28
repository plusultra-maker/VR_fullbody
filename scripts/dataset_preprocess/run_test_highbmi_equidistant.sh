#!/bin/bash

# 测试highbmi数据的预处理脚本（equidistant版本）
# 验证新增功能：gender, bbox归一化, Equidistant hand bbox, visibility

source ~/miniconda3/bin/activate VR_egowholemocap

echo "========================================"
echo "测试 highbmi equidistant 预处理"
echo "========================================"
echo "测试功能："
echo "  1. Gender记录"
echo "  2. BBox归一化表示"
echo "  3. Equidistant Hand BBox (theta/phi)"
echo "  4. Visibility计算 (100%采样, 12px阈值)"
echo "========================================"

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego_equidistant \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd_crop \
  --smplx_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_test_50_equidistant.pkl \
  --use_cropped_3rd \
  --batch_size 32 \
  --hand_bbox_ratio 1.4 \
  --max_samples 50 \
  --visualize \
  --vis_output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_highbmi_test_equidistant

echo ""
echo "✅ 预处理完成!"
echo "输出PKL: data/bedlam_dual/annotations/bedlam_dual_highbmi_test_50_equidistant.pkl"
echo "可视化: data/bedlam_dual/vis_highbmi_test_equidistant/"
echo ""
