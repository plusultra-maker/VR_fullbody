# IKNet 6D Rotation Integration Summary

## Overview
Integrated pre-calculated 6D rotation data from the dataset into the training pipeline to ensure alignment with IKNet requirements and avoid redundant on-the-fly computation.

## Changes

### 1. Dataset (`mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`)
- **Updated `load_annotations`**:
  - Now loads `global_orient_6d` and `body_pose_6d` directly from the PKL file.
  - Computes `left_hand_pose_6d` and `right_hand_pose_6d` on-the-fly if not present in PKL (using `axis_angle_to_6d`).
  - Ensures all 6D rotation data is available in the `info` dictionary.

### 2. Config (`configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet.py`)
- **Updated `CollectDualWithHand`**:
  - Added the following keys to the `keys` list:
    - `global_orient_6d`
    - `body_pose_6d`
    - `left_hand_pose_6d`
    - `right_hand_pose_6d`
  - This ensures these fields are collected from the dataset and passed to the model.

### 3. Detector (`mmpose/models/detectors/dual_view_joint_pose_with_hand.py`)
- **Updated `train_step` and `val_step`**:
  - Modified the logic to explicitly extract the 6D rotation keys from `data_batch` and add them to the `target` dictionary.
  - Previously, only keys starting with `smplx_` were automatically added.
  - Code snippet:
    ```python
    # Add 6D rotation targets if available
    if 'global_orient_6d' in data_batch:
        target['global_orient_6d'] = data_batch['global_orient_6d']
    # ... (similar for other keys)
    ```

### 4. Head (`mmpose/models/heads/body_joint_net_with_IKNet.py`)
- **Updated `get_loss`**:
  - Modified the IKNet rotation loss calculation to prioritize using the pre-calculated 6D rotations from `target`.
  - Added a fallback mechanism to convert from axis-angle (via `smplx_params`) only if the 6D keys are missing.
  - This ensures the loss is calculated against the exact data format provided by the dataset.

## Verification
- **Data Flow**: Dataset -> Config -> Detector -> Head is now fully connected for 6D rotation data.
- **Format**: The 6D rotation format (continuous representation, first 2 columns of rotation matrix) is consistent throughout the pipeline.
- **Fallback**: The system remains robust with a fallback to axis-angle conversion if needed.
