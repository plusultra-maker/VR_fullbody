#!/bin/bash
# Activate conda environment
source ~/miniconda3/bin/activate VR_egowholemocap

cd /home/boyang_intern/VR_fullbody && CUDA_VISIBLE_DEVICES=1 \
    python tools/test.py \
    configs/egofullbody/bedlam_dual_view_test.py \
    work_dirs/bedlam_dual_view_train/20251104_015040/latest.pth \
    --cfg-options evaluation.save_predictions=True

sleep 3
cd /home/boyang_intern/VR_fullbody && python tools/visualize_val_predictions.py --pkl ./visualizations/val_predictions/val_predictions.pkl