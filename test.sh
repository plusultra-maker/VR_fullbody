#!/bin/bash
# Activate conda environment
source ~/miniconda3/bin/activate VR_egowholemocap


cd /home/boyang_intern/VR_fullbody && CUDA_VISIBLE_DEVICES=5 \
    python tools/test.py \
    configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_test.py \
    work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet/20251223_023643/latest.pth \
    --cfg-options evaluation.save_predictions=True

sleep 3
# cd /home/boyang_intern/VR_fullbody && python tools/visualize_val_predictions.py --pkl ./visualizations/val_predictions/val_predictions.pkl

# Convert predictions to motion NPZ
echo "Converting predictions to motion NPZ..."
python tools/convert_predictions_to_motion_npz.py \
    --pred_pkl ./visualizations/val_predictions/val_predictions.pkl \
    --gt_npz_dir /home/boyang_intern/images/vis_test/npz \
    --output_dir ./visualizations/val_predictions/motion_npz
