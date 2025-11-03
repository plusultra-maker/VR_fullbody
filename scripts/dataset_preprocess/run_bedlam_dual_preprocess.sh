#!/bin/bash

# 完整预处理脚本：生成bedlam_dual_full.pkl（所有31,291帧）
# 推荐在 bash 或 tmux 环境下手动激活 conda 环境后再运行本脚本
# 或者自动在 tmux session 中运行如下命令：
# tmux new-session -d -s bedlam_preprocess 'bash /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/run_bedlam_dual_preprocess.sh'

source ~/miniconda3/bin/activate VR_egowholemocap

# 运行完整预处理
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox.py \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --smplx_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_part1.pkl \
  --det_config /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py \
  --det_checkpoint /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
  --batch_size 8 \
  --resume

