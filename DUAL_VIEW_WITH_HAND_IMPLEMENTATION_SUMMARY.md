# Dual-View with Hand Implementation Summary

## Overview
Implemented a new model architecture that explicitly models hands using separate ViT backbones for both Ego and 3rd views. This aims to improve hand pose estimation accuracy by processing high-resolution hand crops.

## Components Implemented

### 1. Config
- **File**: `configs/egofullbody/bedlam_dual_view_joint_train_with_hand.py`
- **Model Type**: `DualViewJointPoseWithHand`
- **Backbones**:
  - `pov_backbone`: UndistortViT (Body Ego)
  - `third_backbone`: ViTWithTaskTokens (Body 3rd)
  - `left_hand_ego_backbone`: ViT (Left Hand Ego)
  - `left_hand_third_backbone`: ViT (Left Hand 3rd)
  - `right_hand_ego_backbone`: ViT (Right Hand Ego)
  - `right_hand_third_backbone`: ViT (Right Hand 3rd)
- **Fusion**: `CrossViewFusionWithHand` (Fuses 6 streams + task tokens)
- **Dataset**: `BedlamDualViewHandDataset`

### 2. Dataset
- **File**: `mmpose/datasets/datasets/egocentric/bedlam_dual_view_hand_dataset.py`
- **Class**: `BedlamDualViewHandDataset`
- **Function**: Inherits from `BedlamDualViewDataset`. Loads hand bounding boxes (`bbox_ego_left_hand`, `left_hand_bbox`, etc.) from PKL.

### 3. Transforms
- **File**: `mmpose/datasets/pipelines/hand_transforms.py`
- **Classes**:
  - `CropHandImages`: Crops hands from POV and 3rd images using BBoxes. Handles missing bboxes (returns black image).
  - `ResizeImageDualWithHand`: Resizes body images and hand images (to 256x256).
  - `ToTensorDualWithHand`: Converts all 6 images to tensors.
  - `NormalizeTensorDualWithHand`: Normalizes all 6 images.
  - `CollectDualWithHand`: Collects all image keys and metadata.

### 4. Model Components
- **Detector**: `mmpose/models/detectors/dual_view_joint_pose_with_hand.py`
  - Class: `DualViewJointPoseWithHand`
  - Logic: Builds 4 extra backbones. Extracts tokens from all 6 streams. Passes them to fusion neck.
- **Fusion Neck**: `mmpose/models/necks/cross_view_fusion_with_hand.py`
  - Class: `CrossViewFusionWithHand`
  - Logic: Adds learnable view embeddings for hand tokens. Concatenates all tokens (Ego, 3rd, LH_Ego, LH_3rd, RH_Ego, RH_3rd, Task). Fuses via Transformer Encoder.

## Usage
To train the model:
```bash
bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_joint_train_with_hand.py 8
```
