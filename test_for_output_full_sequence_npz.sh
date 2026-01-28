#!/bin/bash
# Activate conda environment
source ~/miniconda3/bin/activate VR_egowholemocap

#cd /home/boyang_intern/VR_fullbody && CUDA_VISIBLE_DEVICES=0 \
#    python tools/test.py \
#    configs/egofullbody/bedlam_dual_view_test.py \
#    work_dirs/bedlam_dual_view_train/20251106_122353/latest.pth \
#    --cfg-options evaluation.save_predictions=True

# ========== Old Merged Cropped Version ==========
#cd /home/boyang_intern/VR_fullbody && CUDA_VISIBLE_DEVICES=5 \
#    python tools/test.py \
#    configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped_fullseq_infer_val.py \
#    work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped_0115/20260116_215958/latest.pth \
#    --cfg-options evaluation.save_predictions=True
#
#sleep 3
#
## 可视化预测结果（随机采样20个样本）
#echo "Visualizing predictions (20 random samples)..."
#python tools/visualize_val_predictions.py \
#    --pkl ./visualizations/rp_fullseq_val_predictions/val_predictions.pkl \
#    --output-dir ./visualizations/rp_fullseq_val_predictions_viz \
#    --samples 20
#
## Convert predictions to motion NPZ
#echo "Converting predictions to motion NPZ..."
#python tools/convert_predictions_to_motion_npz.py \
#    --pred_pkl ./visualizations/rp_fullseq_val_predictions/val_predictions.pkl \
#    --ann_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_0115/val_fullseq.pkl \
#    --gt_npz_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
#    --output_dir ./visualizations/rp_fullseq_val_predictions/motion_npz_val_set


# ========== New Equidistant Version ==========
CHECKPOINT_PATH="work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant/20260124_225547/latest.pth"

echo "=========================================="
echo "Running inference on Equidistant model..."
echo "Checkpoint: $CHECKPOINT_PATH"
echo "=========================================="

#cd /home/boyang_intern/VR_fullbody && CUDA_VISIBLE_DEVICES=5 \
#    python tools/test.py \
#    configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant_infer.py \
#    $CHECKPOINT_PATH \
#    --cfg-options evaluation.save_predictions=True

sleep 3

# 可视化预测结果（随机采样20个样本）
echo "Visualizing predictions (20 random samples)..."
python tools/visualize_val_predictions.py \
    --pkl ./visualizations/equidistant_val_predictions/val_predictions.pkl \
    --output-dir ./visualizations/equidistant_val_predictions_viz \
    --samples 20

# Convert predictions to motion NPZ
#echo "Converting predictions to motion NPZ..."
#python tools/convert_predictions_to_motion_npz.py \
#    --pred_pkl ./visualizations/equidistant_val_predictions/val_predictions.pkl \
#    --ann_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/val.pkl \
#    --gt_npz_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
#    --output_dir ./visualizations/equidistant_val_predictions/motion_npz_val_set