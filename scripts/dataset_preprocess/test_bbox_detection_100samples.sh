#!/bin/bash

# 测试脚本：验证bbox检测功能
# 
# 目标：
#   1. rp_full_seq_1000: 处理100个样本，验证human detection可以得到有效的3rd bbox
#   2. highbmi_5000: 处理100个样本，验证加了--symlink_root后正常工作且与rp兼容
#
# 变更：
#   - 默认bbox扩展ratio: 1.5 -> 1.2
#   - 两个数据集都使用--symlink_root参数

source ~/miniconda3/bin/activate VR_egowholemocap
CUDA_VISIBLE_DEVICES=0

echo "==========================================="
echo "测试1: rp_full_seq_1000 (100个样本)"
echo "验证: human detection可以得到有效的3rd bbox"
echo "==========================================="

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D.py \
  --pov_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego \
  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd \
  --smplx_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/rp_full_seq_1000/be_seq_rp_full_seq.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/test_rp_100samples.pkl \
  --det_config /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py \
  --det_checkpoint /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
  --batch_size 32 \
  --visualize \
  --vis_output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_rp_100 \
  --symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual \
  --max_samples 100

if [ $? -ne 0 ]; then
    echo "❌ rp_full_seq_1000 测试失败！"
    exit 1
fi

echo ""
echo "==========================================="
echo "测试2: highbmi_5000 (100个样本)"
echo "验证: 加了--symlink_root后正常工作且与rp兼容"
echo "==========================================="

python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D.py \
  --pov_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_ego \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --smplx_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --csv_path /home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv \
  --output_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/test_highbmi_100samples.pkl \
  --det_config /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py \
  --det_checkpoint /home/boyang_intern/VR_fullbody/pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth \
  --batch_size 32 \
  --visualize \
  --vis_output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_test_highbmi_100 \
  --symlink_root /home/boyang_intern/VR_fullbody/data/bedlam_dual \
  --max_samples 100

if [ $? -ne 0 ]; then
    echo "❌ highbmi_5000 测试失败！"
    exit 1
fi

echo ""
echo "==========================================="
echo "✅ 所有测试通过！"
echo "==========================================="
echo ""
echo "检查结果："
echo "1. rp PKL: data/bedlam_dual/annotations/test_rp_100samples.pkl"
echo "2. highbmi PKL: data/bedlam_dual/annotations/test_highbmi_100samples.pkl"
echo "3. rp 可视化: data/bedlam_dual/vis_test_rp_100/"
echo "4. highbmi 可视化: data/bedlam_dual/vis_test_highbmi_100/"
echo ""
echo "下一步: 检查两个PKL文件，验证bbox_3rd_raw的score是否大于0"
