# IKNet Rotation Metrics Integration Summary

## Objective
Enable evaluation of IKNet rotation outputs (`pred_body_rot`, `pred_lhand_rot`, `pred_rhand_rot`) during validation.

## Changes Made

### 1. Config Update
**File:** `configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet.py`

*   **`val_pipeline`**:
    *   Removed `smplx_params` from `keys` (it was unused in `forward_test` via `data_batch`).
    *   Added `smplx_params` to `meta_keys`. This ensures the Ground Truth SMPLX parameters (axis-angle) are passed to `img_metas` during validation.
*   **`evaluation`**:
    *   Added `'smplx-param-error'` to the `metric` list. This triggers the rotation error calculation in the dataset's `evaluate` method.

### 2. Detector Update
**File:** `mmpose/models/detectors/dual_view_joint_pose_with_hand.py`

*   **`forward_test`**:
    *   Added logic to transfer predicted rotations from the model output to the results dictionary:
        *   `pred_body_rot` -> `results['pred_body_rot']`
        *   `pred_lhand_rot` -> `results['pred_lhand_rot']`
        *   `pred_rhand_rot` -> `results['pred_rhand_rot']`
    *   Added logic to extract Ground Truth SMPLX parameters from `img_metas`:
        *   Iterates over the batch in `img_metas`.
        *   Stacks the `smplx_params` dictionaries.
        *   Stores the result in `results['smplx_params_gt']`.

## Verification
*   **Dataset Logic**: Verified `bedlam_dual_view_dataset.py`'s `evaluate` method. It checks for `smplx-param-error` in metrics and uses `pred_body_rot` (etc.) and `smplx_params_gt` to compute L1/L2 errors for global orientation, body pose, and hand poses.
*   **Data Flow**:
    *   GT: `Dataset` -> `Pipeline (Collect)` -> `img_metas` -> `Detector (forward_test)` -> `results['smplx_params_gt']` -> `Dataset (evaluate)`.
    *   Pred: `Model (Head)` -> `output` -> `Detector (forward_test)` -> `results['pred_..._rot']` -> `Dataset (evaluate)`.

## Expected Output
During validation, you should now see additional metrics in the log:
*   `Param_global_orient_l1` / `l2`
*   `Param_body_pose_l1` / `l2`
*   `Param_left_hand_pose_l1` / `l2`
*   `Param_right_hand_pose_l1` / `l2`
*   `Param_global_orient_6d_l1` / `l2` (etc.)
