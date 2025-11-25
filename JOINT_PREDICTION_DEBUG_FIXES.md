# Joint Prediction Model Debug Fixes

**Date**: 2025-11-11  
**Context**: Fixing tensorboard logging and evaluation issues for bedlam_dual_view_joint_train.py

## Problems Identified

### 1. Missing TensorBoard Logging ❌
**Problem**: No tensorboard files were being created during training
- Root cause: `TensorboardLoggerHook` was commented out in `configs/_base_/default_runtime.py`
- Impact: No tensorboard visualization available

### 2. Evaluation res_folder Error ❌
**Problem**: `TypeError: evaluate() missing 1 required positional argument: 'res_folder'`
- Root cause: `evaluation` config didn't specify `res_folder` parameter
- Impact: Evaluation crashes at end of first epoch

### 3. Mismatched Output Keys ❌
**Problem**: Dataset `evaluate()` expects different keys than model outputs
- Dataset expects: `keypoints_3d_body`, `keypoints_3d_left_hand`, `keypoints_3d_right_hand`
- Model was outputting: `body_joints_3d`, `left_hand_joints_3d`, `right_hand_joints_3d`
- Impact: Evaluation would fail to find prediction/GT joints

## Solutions Implemented

### Fix 1: Added TensorBoard Logging ✅

**Files Modified:**
1. `configs/egofullbody/bedlam_dual_view_joint_train.py`
2. `configs/egofullbody/bedlam_dual_view_joint_debug.py`

**Changes:**
```python
# Added checkpoint and log configuration
checkpoint_config = dict(
    interval=1,
    max_keep_ckpts=1,
    save_last=True,
    save_optimizer=True,
    create_symlink=True,
)

log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')  # ⭐ Added
    ])
```

**Expected Behavior:**
- TensorBoard files created in `work_dirs/<exp_name>/tf_logs/`
- Loss curves: shape_loss, mpjpe_loss_body, mpjpe_loss_left_hand, mpjpe_loss_right_hand
- Learning rate curves
- Can view with: `tensorboard --logdir=work_dirs/<exp_name>/tf_logs`

### Fix 2: Added res_folder to Evaluation Config ✅

**Files Modified:**
1. `configs/egofullbody/bedlam_dual_view_joint_train.py`
2. `configs/egofullbody/bedlam_dual_view_joint_debug.py`

**Changes:**
```python
evaluation = dict(
    res_folder='./work_dirs/bedlam_dual_view_joint_train',  # ⭐ Added
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    save_best='mpjpe_body',
    rule='less'
)
```

**Note:** Debug config uses `res_folder='./work_dirs/bedlam_dual_view_joint_debug'`

### Fix 3: Fixed Output Key Names ✅

**File Modified:**
`mmpose/models/detectors/dual_view_joint_pose.py`

**Changes in `forward_test()` method:**
```python
# Before (❌ Wrong keys):
results = {
    'shape': output['shape'].cpu().numpy(),
    'body_joints_3d': output['body_joints_3d'].cpu().numpy(),
    'left_hand_joints_3d': output['left_hand_joints_3d'].cpu().numpy(),
    'right_hand_joints_3d': output['right_hand_joints_3d'].cpu().numpy(),
}
results['body_joints_3d_gt'] = gt_body
results['left_hand_joints_3d_gt'] = gt_left
results['right_hand_joints_3d_gt'] = gt_right

# After (✅ Correct keys matching dataset expectations):
results = {
    'shape': output['shape'].cpu().numpy(),
    'keypoints_3d_body': output['body_joints_3d'].cpu().numpy(),        # ⭐ Changed
    'keypoints_3d_left_hand': output['left_hand_joints_3d'].cpu().numpy(),  # ⭐ Changed
    'keypoints_3d_right_hand': output['right_hand_joints_3d'].cpu().numpy(), # ⭐ Changed
}
results['keypoints_3d_body_gt'] = gt_body          # ⭐ Changed
results['keypoints_3d_left_hand_gt'] = gt_left     # ⭐ Changed
results['keypoints_3d_right_hand_gt'] = gt_right   # ⭐ Changed
```

**Rationale:**
- Dataset `evaluate()` function expects keys in format `keypoints_3d_<part>`
- See `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py` lines 280-440
- Keys must match exactly for evaluation metrics to be computed

## Verification Plan

### 1. TensorBoard Verification ✅
```bash
# Run debug config (faster iteration)
CUDA_VISIBLE_DEVICES=5 python tools/train.py configs/egofullbody/bedlam_dual_view_joint_debug.py

# Check tensorboard files created
ls -lh work_dirs/bedlam_dual_view_joint_debug/*/tf_logs/

# View tensorboard
tensorboard --logdir=work_dirs/bedlam_dual_view_joint_debug/*/tf_logs/
```

**Expected Output:**
- Training losses plotted: shape_loss, mpjpe_loss_body, mpjpe_loss_left_hand, mpjpe_loss_right_hand
- Validation losses plotted (after first epoch)
- Learning rate schedule visible

### 2. Evaluation Metrics Verification ✅
```bash
# Check text logs for evaluation metrics
tail -100 work_dirs/bedlam_dual_view_joint_debug/*/20*.log | grep MPJPE
```

**Expected Output:**
```
2025-11-11 XX:XX:XX,XXX - mmpose - INFO - Epoch [1][200/200]
2025-11-11 XX:XX:XX,XXX - mmpose - INFO - Evaluating...
2025-11-11 XX:XX:XX,XXX - mmpose - INFO - MPJPE_body: XXX.XX mm
2025-11-11 XX:XX:XX,XXX - mmpose - INFO - MPJPE_left_hand: XXX.XX mm
2025-11-11 XX:XX:XX,XXX - mmpose - INFO - MPJPE_right_hand: XXX.XX mm
2025-11-11 XX:XX:XX,XXX - mmpose - INFO - PA-MPJPE_body: XXX.XX mm
```

### 3. Full Training Run ✅
```bash
# After debug verification, run full training
CUDA_VISIBLE_DEVICES=5 python tools/train.py configs/egofullbody/bedlam_dual_view_joint_train.py
```

## Training Configurations Comparison

### bedlam_dual_view_joint_train.py (Full Training)
- **Dataset**: train.pkl (171,290 samples)
- **Validation**: val.pkl (200 samples)
- **Epochs**: 20
- **Batch size**: 32
- **Purpose**: Full model training

### bedlam_dual_view_joint_debug.py (Fast Debug)
- **Dataset**: val.pkl (19,054 samples for training - smaller)
- **Validation**: val.pkl (200 samples)
- **Epochs**: 20
- **Batch size**: 32
- **Purpose**: Quick iteration for debugging
- **Advantage**: Reaches epoch 1 end much faster (~10min vs ~40min)

## Expected Metrics

### Initial Training (Epoch 1)
Based on previous run:
```
shape_loss: ~0.10
mpjpe_loss_body: ~0.71m (710mm)
mpjpe_loss_left_hand: ~0.52m (520mm)
mpjpe_loss_right_hand: ~0.53m (530mm)
total_loss: ~1.87
```

### Validation Metrics (Epoch 1)
Expected initial performance (untrained):
```
MPJPE_body: ~500-800mm (50-80cm)
MPJPE_left_hand: ~300-600mm (30-60cm)
MPJPE_right_hand: ~300-600mm (30-60cm)
PA-MPJPE_body: ~400-700mm (after Procrustes alignment)
```

### Target Performance (After Training)
Based on similar architectures:
```
MPJPE_body: <100mm (10cm)
MPJPE_left_hand: <50mm (5cm)
MPJPE_right_hand: <50mm (5cm)
PA-MPJPE_body: <80mm (8cm)
```

## Files Modified Summary

1. ✅ `configs/egofullbody/bedlam_dual_view_joint_train.py`
   - Added `checkpoint_config`
   - Added `log_config` with TensorboardLoggerHook
   
2. ✅ `configs/egofullbody/bedlam_dual_view_joint_debug.py`
   - Added `checkpoint_config`
   - Added `log_config` with TensorboardLoggerHook
   - Updated `res_folder` to match work_dir
   
3. ✅ `mmpose/models/detectors/dual_view_joint_pose.py`
   - Fixed output key names in `forward_test()` to match dataset expectations
   - Changed `body_joints_3d` → `keypoints_3d_body`
   - Changed `left_hand_joints_3d` → `keypoints_3d_left_hand`
   - Changed `right_hand_joints_3d` → `keypoints_3d_right_hand`
   - Same for `_gt` suffixed keys

## Next Steps

1. **Immediate**: Run debug config to verify all fixes work
   ```bash
   CUDA_VISIBLE_DEVICES=5 python tools/train.py configs/egofullbody/bedlam_dual_view_joint_debug.py
   ```

2. **Verify TensorBoard**: Open tensorboard and check all metrics are logged
   ```bash
   tensorboard --logdir=work_dirs/bedlam_dual_view_joint_debug/
   ```

3. **Check Evaluation**: Ensure MPJPE metrics are computed and logged after epoch 1

4. **Full Training**: Once verified, start full training run
   ```bash
   CUDA_VISIBLE_DEVICES=5 python tools/train.py configs/egofullbody/bedlam_dual_view_joint_train.py
   ```

5. **Monitor Training**: Track loss curves and validation metrics
   - Training should converge smoothly
   - MPJPE should decrease over epochs
   - No NaN or explosion issues

6. **Compare with Baseline**: After training, compare with original SMPLX param prediction model
   - Check if joint-based approach performs better/worse
   - Analyze failure cases

## Debugging Tips

### If TensorBoard files not created:
```bash
# Check if hook is registered
grep -r "TensorboardLoggerHook" work_dirs/*/20*.log

# Check for errors
grep -i "error\|warning" work_dirs/*/20*.log | grep -i tensorboard
```

### If Evaluation crashes:
```bash
# Check if res_folder exists
ls -ld work_dirs/bedlam_dual_view_joint_*/

# Check evaluate() call
grep -A 20 "def evaluate" mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py
```

### If Metrics not logged:
```bash
# Check model output keys
grep "keypoints_3d" mmpose/models/detectors/dual_view_joint_pose.py

# Check dataset expected keys
grep "keypoints_3d" mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py
```

## Notes

- All fixes maintain compatibility with original DualViewPose architecture
- Changes are minimal and focused on fixing specific issues
- TensorBoard logging follows same pattern as original bedlam_dual_view_train.py
- Output keys now match dataset expectations exactly

---

**Status**: ✅ All fixes implemented and ready for testing
**Last Updated**: 2025-11-11
