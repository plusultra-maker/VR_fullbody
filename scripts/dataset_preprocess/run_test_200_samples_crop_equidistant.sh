#!/bin/bash

# 测试crop版本的200个随机样本预处理脚本

source ~/miniconda3/bin/activate VR_egowholemocap

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid_test.py \
  --pov_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego_equidistant \
  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd_crop \
  --smplx_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/rp_full_seq_1000/be_seq_rp_full_seq.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_cropped_test_200_equidistant.pkl \
  --use_cropped_3rd \
  --bbox_pkl_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd_crop \
  --batch_size 32 \
  --hand_bbox_ratio 1.35 \
  --num_samples 20 \
  --random_seed 42


python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop_equid_test.py \
  --pov_img_dir /home/boyang_intern/images/new_test/new_test_ego_equidistant \
  --third_img_dir /home/boyang_intern/images/new_test/new_test_3rd_crop \
  --smplx_dir /home/boyang_intern/images/new_test/new_test_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/new_test/be_seq_rp_final_p1_filtered.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_new_test_200_equidistant.pkl \
  --use_cropped_3rd \
  --bbox_pkl_dir /home/boyang_intern/images/new_test/new_test_3rd_crop \
  --batch_size 32 \
  --hand_bbox_ratio 1.35 \
  --num_samples 10 \
  --random_seed 42

echo "Test preprocessing complete!"
