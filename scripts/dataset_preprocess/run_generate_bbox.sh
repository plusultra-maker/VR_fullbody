#!/bin/bash

# Script to generate bboxes for 3rd view images in BEDLAM dataset
# This is a lightweight script to focus on detection only.

# Activate environment
source ~/miniconda3/bin/activate VR_egowholemocap
CUDA_VISIBLE_DEVICES=0

# Paths for detection model
DET_CONFIG="/home/boyang_intern/VR_fullbody/pretrained_models/mmdet/mmdet_faster_rcnn_r50_fpn_coco.py"
DET_CHECKPOINT="/home/boyang_intern/VR_fullbody/pretrained_models/mmdet/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth"
REF_PKL_HIGHBMI="/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_highbmi_full_global_hand_dual_2D_visib_1210.pkl"
REF_PKL_RP="/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_fullseq_0105.pkl"

OUT_ROOT="/home/boyang_intern/VR_fullbody/data/bedlam_dual"
LIST_DIR="$OUT_ROOT/debug_sample_lists"
VIS_EXISTING_DIR="$OUT_ROOT/vis_existing_bbox_samples"
VIS_NEW_DIR="$OUT_ROOT/vis_new_bbox_samples"

mkdir -p "$LIST_DIR" "$VIS_EXISTING_DIR" "$VIS_NEW_DIR"

echo "==== [1/3] Sample + visualize EXISTING bboxes (10 each) ===="

echo "Sampling from: $REF_PKL_RP"
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/sample_and_visualize_existing_bboxes.py \
  --pkl_path "$REF_PKL_RP" \
  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd \
  --out_dir "$VIS_EXISTING_DIR/rp_fullseq_0105" \
  --out_list "$LIST_DIR/rp_fullseq_0105_10.txt" \
  --num_samples 10 \
  --seed 123

echo "Sampling from: $REF_PKL_HIGHBMI"
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/sample_and_visualize_existing_bboxes.py \
  --pkl_path "$REF_PKL_HIGHBMI" \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --out_dir "$VIS_EXISTING_DIR/highbmi_visib_1210" \
  --out_list "$LIST_DIR/highbmi_visib_1210_10.txt" \
  --num_samples 10 \
  --seed 123

echo ""
echo "==== [2/3] Generate NEW bboxes for the SAME rp 10 images ===="
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/generate_bbox_for_3rd_view.py \
  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd \
  --image_list "$LIST_DIR/rp_fullseq_0105_10.txt" \
  --output_pkl "$OUT_ROOT/annotations_bbox_only/rp_fullseq_0105_new_10.pkl" \
  --det_config $DET_CONFIG \
  --det_checkpoint $DET_CHECKPOINT \
  --batch_size 4 \
  --bbox_ratio 1.5 \
  --visualize \
  --vis_output_dir "$VIS_NEW_DIR/rp_fullseq_0105" \
  --conf_thr 0.5 \
  --compare_pkl "$REF_PKL_RP"

echo ""
echo "==== [3/3] Generate NEW bboxes for the SAME highbmi 10 images ===="
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/generate_bbox_for_3rd_view.py \
  --third_img_dir /home/boyang_intern/images/highbmi_5000/highbmi_image_3rd \
  --image_list "$LIST_DIR/highbmi_visib_1210_10.txt" \
  --output_pkl "$OUT_ROOT/annotations_bbox_only/highbmi_visib_1210_new_10.pkl" \
  --det_config $DET_CONFIG \
  --det_checkpoint $DET_CHECKPOINT \
  --batch_size 4 \
  --bbox_ratio 1.5 \
  --visualize \
  --vis_output_dir "$VIS_NEW_DIR/highbmi_visib_1210" \
  --conf_thr 0.5 \
  --compare_pkl "$REF_PKL_HIGHBMI"

echo ""
echo "==== Done ===="
