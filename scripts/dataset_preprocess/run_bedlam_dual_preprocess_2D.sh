#!/bin/bash

# 增量预处理脚本：从已有的part1.pkl读取bbox缓存，生成完整的bedlam_dual_highbmi_full.pkl
# ⭐ 特性：
#   - 复用已有的bbox数据（跳过耗时的bbox检测）
#   - 只检测新增图片的bbox
#   - 重新计算所有关节位置（确保一致性）
#   - 使用CSV中的Yaw旋转修正global_orient
#
# 推荐在 bash 或 tmux 环境下手动激活 conda 环境后再运行本脚本
# 或者自动在 tmux session 中运行如下命令：
# tmux new-session -d -s bedlam_preprocess 'bash /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/run_bedlam_dual_preprocess.sh'

source ~/miniconda3/bin/activate VR_egowholemocap
CUDA_VISIBLE_DEVICES=1

# 运行增量预处理
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_2D.py \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --smplx_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --read_from_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_full_global_hand_fixed_6D.pkl \
  --csv_path /home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_full_global_hand_fixed_2D_new.pkl \
  --det_config /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py \
  --det_checkpoint /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
  --batch_size 8 \
  --resume

