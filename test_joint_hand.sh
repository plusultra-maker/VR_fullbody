#!/bin/bash
# Activate conda environment
source ~/miniconda3/bin/activate VR_egowholemocap

# Define paths
CONFIG="configs/egofullbody/bedlam_dual_view_joint_test_with_hand.py"
CHECKPOINT="work_dirs/bedlam_dual_view_joint_train/20251127_211853/latest.pth"
RESULT_FILE="visualizations/joint_val_predictions/val_predictions.pkl"

# Run Test
echo "Running test with config: $CONFIG"
echo "Checkpoint: $CHECKPOINT"

cd /home/boyang_intern/VR_fullbody && CUDA_VISIBLE_DEVICES=0 \
    python tools/test.py \
    $CONFIG \
    $CHECKPOINT \
    --out $RESULT_FILE \
    --cfg-options evaluation.save_predictions=True

# Run Visualization
echo "Running visualization..."
cd /home/boyang_intern/VR_fullbody && \
    python tools/visualize_joint_predictions.py \
    --pkl $RESULT_FILE \
    --output-dir visualizations/joint_val_predictions_viz

echo "Done!"
