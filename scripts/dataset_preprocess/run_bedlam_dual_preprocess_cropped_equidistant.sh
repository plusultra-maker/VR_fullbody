#!/bin/bash

# 双视角预处理脚本 (Cropped 3rd View Version)
# 
# 功能：
#   处理预裁剪的3rd view图像
#   计算2D关节GT (基于原始全图2560x1440，然后转换到crop坐标)
#   计算手部BBox
#
# 推荐在 bash 或 tmux 环境下手动激活 conda 环境后再运行本脚本

source ~/miniconda3/bin/activate VR_egowholemocap
CUDA_VISIBLE_DEVICES=0

# 运行预处理 (全量模式 + 随机20个可视化)

echo "Running preprocessing for Cropped 3rd View (Full Run)..."

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego_equidistant \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd_crop \
  --smplx_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_cropped_equidistant_0123.pkl \
  --use_cropped_3rd \
  --batch_size 32 \
  --visualize \
  --vis_output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_highbmi_crop_equidistant_random20 \
  --bbox_ratio 1.25 \
  --hand_bbox_ratio 1.35 \
  --symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual \
  --resume


python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid.py \
  --pov_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego_equidistant \
  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd_crop \
  --smplx_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/rp_full_seq_1000/be_seq_rp_full_seq.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_cropped_equidistant_0123.pkl \
  --use_cropped_3rd \
  --batch_size 32 \
  --visualize \
  --vis_output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_crop_equidistant_random20 \
  --bbox_ratio 1.25 \
  --hand_bbox_ratio 1.35 \
  --symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual \
  --resume


echo "Done."
