#!/bin/bash
source ~/miniconda3/bin/activate VR_egowholemocap

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/visualize_trans_debug.py \
  --pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_0108.pkl \
  --csv /home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv \
  --eval_list /home/boyang_intern/VR_fullbody/data/bedlam_dual/debug_vis_highbmi_200samples/eval_3rd_examples.txt \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --smplx_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz \
  --output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/debug_vis_trans
