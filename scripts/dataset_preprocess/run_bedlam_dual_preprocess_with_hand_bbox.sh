#!/bin/bash

# 双视角2D关节GT及手部BBox预处理脚本
# 
# 功能：
#   
#   2. 计算3rd view的2D关节GT (Pinhole)
#   3. 计算Ego view的2D关节GT (Fisheye)
#   4. 计算Ego view的手部BBox (256x256 centered on wrist)
#
# 推荐在 bash 或 tmux 环境下手动激活 conda 环境后再运行本脚本

source ~/miniconda3/bin/activate VR_egowholemocap
CUDA_VISIBLE_DEVICES=0

# 运行预处理


#python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D.py \
#  --pov_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego \
#  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd \
#  --smplx_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
#  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
#  --csv_path /home/boyang_intern/images/rp_full_seq_1000/be_seq_rp_full_seq.csv \
#  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_0108.pkl \
#  --det_config /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py \
#  --det_checkpoint /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
#  --batch_size 32 \
#  --resume \
#  --visualize \
#  --vis_output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_dual_2d_check \
#  --symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D.py \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --smplx_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_0108.pkl \
  --det_config /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py \
  --det_checkpoint /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
  --batch_size 32 \
  --resume \
  --visualize \
  --vis_output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_dual_2d_check \
  --symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual


#python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D.py \
#  --pov_img_dir /home/boyang_intern/images/vis_test/pov \
#  --third_img_dir /home/boyang_intern/images/vis_test/3rd \
#  --smplx_dir /home/boyang_intern/images/vis_test/npz \
#  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
#  --read_from_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_full_global_hand_fixed_2D_new.pkl \
#  --csv_path /home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv \
#  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_hand_vis_1210/vis_test.pkl \
#  --det_config /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py \
#  --det_checkpoint /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
#  --batch_size 8 \
#  --resume \
#  --visualize \
#  --vis_output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_dual_2d_check

