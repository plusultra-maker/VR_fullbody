# Equidistant Model Inference Setup

Created: 2026-01-25

## Overview

Created inference configuration and testing script for the Equidistant version of the dual-view hand pose model.

## Files Created

### 1. Inference Config
**File**: `configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant_infer.py`

Key differences from training config:
- Removed training-specific settings (optimizer, lr_config, total_epochs, checkpoint_config, log_config)
- Set `pretrained=None` (loads from checkpoint)
- Set `iknet_checkpoint=None` (loads from full model checkpoint)
- Only test pipeline and dataset (no train/val)
- Dataset uses validation split (`val.pkl`)
- `test_mode=True`, `force_full_test=True`
- Increased `samples_per_gpu=32` for faster inference
- Evaluation saves predictions to `./visualizations/equidistant_val_predictions`

### 2. Updated Test Script
**File**: `test_for_output_full_sequence_npz.sh`

Changes:
- Commented out old merged cropped version
- Added new Equidistant version section
- Updated checkpoint path to: `work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant/20260124_225547/latest.pth`
- Output directories:
  - Predictions: `./visualizations/equidistant_val_predictions/val_predictions.pkl`
  - Visualizations: `./visualizations/equidistant_val_predictions_viz`
  - NPZ files: `./visualizations/equidistant_val_predictions/motion_npz_val_set`

## Pipeline Flow

1. **Inference** (`tools/test.py`):
   - Loads checkpoint from `work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant/20260124_225547/latest.pth`
   - Uses config `bedlam_dual_view_joint_train_with_hand_IKNet_equidistant_infer.py`
   - Runs on validation set (`val.pkl`)
   - Saves predictions to `./visualizations/equidistant_val_predictions/val_predictions.pkl`

2. **Visualization** (`tools/visualize_val_predictions.py`):
   - Loads predictions PKL
   - Randomly samples 20 examples
   - Creates side-by-side image visualizations
   - Generates interactive 3D HTML plots (GT vs Pred)
   - Saves to `./visualizations/equidistant_val_predictions_viz/`

3. **NPZ Conversion** (`tools/convert_predictions_to_motion_npz.py`):
   - Converts predictions to SMPLX motion NPZ format
   - Groups frames by sequence
   - Saves to `./visualizations/equidistant_val_predictions/motion_npz_val_set/`

## Usage

### Run full pipeline:
```bash
bash test_for_output_full_sequence_npz.sh
```

### Run individual steps:

1. Inference only:
```bash
cd /home/boyang_intern/VR_fullbody && CUDA_VISIBLE_DEVICES=5 \
    python tools/test.py \
    configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant_infer.py \
    work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant/20260124_225547/latest.pth \
    --cfg-options evaluation.save_predictions=True
```

2. Visualization only:
```bash
python tools/visualize_val_predictions.py \
    --pkl ./visualizations/equidistant_val_predictions/val_predictions.pkl \
    --output-dir ./visualizations/equidistant_val_predictions_viz \
    --samples 20
```

3. NPZ conversion only:
```bash
python tools/convert_predictions_to_motion_npz.py \
    --pred_pkl ./visualizations/equidistant_val_predictions/val_predictions.pkl \
    --ann_pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/val.pkl \
    --gt_npz_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_gt_npz \
    --output_dir ./visualizations/equidistant_val_predictions/motion_npz_val_set
```

## Compatibility

### Dataset
- Uses `BedlamDualViewHandEquidistantDataset`
- Inherits `evaluate()` method from parent class `BedlamDualViewDataset`
- Supports all equidistant-specific features:
  - Gender encoding
  - Normalized bboxes (3rd view)
  - Equidistant hand bboxes (ego view)
  - Visibility masking

### Model
- `DualViewJointPoseWithHandEquidistant`
- Supports:
  - Equidistant hand cropping
  - BBox embeddings
  - Gender-aware IKNet
  - Visibility-based attention masking

### Pipeline
All visualization and conversion tools are generic and work with the equidistant version:
- `tools/visualize_val_predictions.py` - handles all joint types
- `tools/convert_predictions_to_motion_npz.py` - agnostic to preprocessing method

## Verification Checklist

✅ Inference config created and matches pattern from merged_cropped version
✅ Test script updated with correct checkpoint path
✅ Dataset class inherits evaluate() method with prediction saving
✅ Model forward_test() extracts GT data for evaluation
✅ Pipeline components (CollectDualWithHandEquidistant) exist
✅ Visualization tools are generic and compatible
✅ NPZ conversion tools are generic and compatible

## Expected Output

After running the test script, you should have:

1. **Predictions PKL**:
   - Path: `./visualizations/equidistant_val_predictions/val_predictions.pkl`
   - Contains: 20 random samples with pred/GT joints, images, SMPLX params

2. **Visualizations**:
   - Directory: `./visualizations/equidistant_val_predictions_viz/`
   - Files:
     - `images/sample_*_images.png` - side-by-side POV and 3rd view
     - `html/sample_*_body.html` - interactive 3D body joints
     - `html/sample_*_left_hand.html` - interactive 3D left hand
     - `html/sample_*_right_hand.html` - interactive 3D right hand

3. **Motion NPZ**:
   - Directory: `./visualizations/equidistant_val_predictions/motion_npz_val_set/`
   - Files: One NPZ per sequence with full SMPLX motion data

## Notes

- The equidistant model was trained on data with:
  - Gender encoding
  - Equidistant hand crops (sphere-based)
  - BBox embeddings
  - Visibility-based attention masking (threshold=0.25)
  
- Evaluation metrics calculated:
  - MPJPE_body (25 joints)
  - MPJPE_left_hand (15 joints, wrist-local)
  - MPJPE_right_hand (15 joints, wrist-local)
  - PA-MPJPE (with Procrustes alignment)
  - SMPLX parameter errors (global_orient, body_pose, etc.)

- The inference uses the same preprocessing pipeline as training, ensuring consistency.
