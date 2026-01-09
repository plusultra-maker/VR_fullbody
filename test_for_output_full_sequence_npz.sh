#!/bin/bash
# Activate conda environment
source ~/miniconda3/bin/activate VR_egowholemocap

#cd /home/boyang_intern/VR_fullbody && CUDA_VISIBLE_DEVICES=0 \
#    python tools/test.py \
#    configs/egofullbody/bedlam_dual_view_test.py \
#    work_dirs/bedlam_dual_view_train/20251106_122353/latest.pth \
#    --cfg-options evaluation.save_predictions=True


cd /home/boyang_intern/VR_fullbody && CUDA_VISIBLE_DEVICES=5 \
    python tools/test.py \
    configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_merged_test_rp_seq.py \
    work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_merged/20260105_160807/latest.pth \
    --cfg-options evaluation.save_predictions=True

sleep 3
# cd /home/boyang_intern/VR_fullbody && python tools/visualize_val_predictions.py --pkl ./visualizations/val_predictions/val_predictions.pkl

# Convert predictions to motion NPZ
echo "Converting predictions to motion NPZ..."
python tools/convert_predictions_to_motion_npz.py \
    --pred_pkl ./visualizations/rp_seq_predictions/val_predictions.pkl \
    --ann_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_merged_0105/rp_full_seq_1000_train.pkl \
    --gt_npz_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
    --output_dir ./visualizations/rp_seq_predictions/motion_npz_train_set
