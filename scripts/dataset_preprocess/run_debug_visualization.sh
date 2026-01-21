#!/bin/bash
source ~/miniconda3/bin/activate VR_egowholemocap

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/visualize_debug_samples.py \
  --pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_0108.pkl \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/debug_vis_highbmi_200samples \
  --num_samples 200
