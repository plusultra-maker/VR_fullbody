#!/bin/bash

# 测试脚本：处理200个随机样本以验证修改后的Method B逻辑
# 
# 修改内容：
#   1. 使用Method B - 先用原始参数FK，再对所有joints/vertices应用世界变换
#   2. 统一hand visibility计算中的vertex变换逻辑
#   3. 保持global_orient和transl的存储方式不变（仍存储修正后的值）

source ~/miniconda3/bin/activate VR_egowholemocap
export CUDA_VISIBLE_DEVICES=0

# 测试用的小样本数据集
# 修改main函数使其只处理200个随机样本

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_test.py \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --smplx_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_test_200_method_b.pkl \
  --det_config /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py \
  --det_checkpoint /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
  --batch_size 32 \
  --visualize \
  --vis_output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_200_method_b \
  --num_samples 200 \
  --random_seed 42

echo "Test preprocessing complete!"
echo "Output PKL: /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_test_200_method_b.pkl"
echo "Visualization: /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_200_method_b"
