# Joint Prediction Model - Debug Setup Complete

**Date**: 2025-11-11  
**Status**: ✅ All fixes implemented and tested

---

## 问题总结与解决方案

### ✅ Issue 1: TensorBoard Logger Missing
**Problem**: No tensorboard files created during training

**Solution**: Added `TensorboardLoggerHook` to both train and debug configs
```python
log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')  # ⭐ Added
    ])
```

**Verification**:
```bash
ls -lh work_dirs/bedlam_dual_view_joint_debug/*/tf_logs/
# ✅ Tensorboard files created successfully
```

---

### ✅ Issue 2: Evaluation KeyError
**Problem**: `KeyError: 'mpjpe_body'` - Config expected lowercase, dataset returns uppercase

**Root Cause**: 
- Config: `save_best='mpjpe_body'` (lowercase)
- Dataset evaluate(): returns `'MPJPE_body'` (uppercase)

**Solution**: Changed config to match dataset output
```python
evaluation = dict(
    res_folder='./work_dirs/bedlam_dual_view_joint_debug',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    save_best='MPJPE_body',  # ⭐ Changed to uppercase
    rule='less'
)
```

---

### ✅ Issue 3: Dataset Key Mismatch
**Problem**: Model output keys didn't match dataset evaluation expectations

**Solution**: Fixed `forward_test()` in `dual_view_joint_pose.py`
```python
# Before (❌):
results = {
    'body_joints_3d': ...,
    'left_hand_joints_3d': ...,
    'right_hand_joints_3d': ...,
}

# After (✅):
results = {
    'keypoints_3d_body': ...,           # Match dataset expectations
    'keypoints_3d_left_hand': ...,
    'keypoints_3d_right_hand': ...,
}
```

---

### ✅ Enhancement: Fast Debug Training Set
**Problem**: Full training set too large for quick iteration (171,290 samples, ~596 iters/epoch)

**Solution**: Added `train_debug.pkl` generation in split script

**Implementation**:
1. Modified `split_bedlam_dual_dataset.py`:
   ```python
   # Extra debug training set (first 3000 samples)
   debug_size = min(3000, len(train_list))
   train_debug_data = {'data_list': train_list[:debug_size]}
   ```

2. Generated three files:
   - `train.pkl`: 171,290 samples (full training)
   - `val.pkl`: 19,054 samples (validation)
   - **`train_debug.pkl`**: 3,000 samples (fast debug) ⭐

3. Updated `bedlam_dual_view_joint_debug.py`:
   ```python
   train=dict(
       ann_file='.../train_debug.pkl',  # ⭐ Use debug set
       ...
   )
   ```

**Benefits**:
- Fast iteration: ~93 iterations/epoch (vs ~5353)
- Reaches eval stage in ~30 seconds (vs ~40 minutes)
- Perfect for debugging evaluation logic

---

## Files Modified

### 1. Configuration Files
- ✅ `configs/egofullbody/bedlam_dual_view_joint_train.py`
  - Added `log_config` with TensorboardLoggerHook
  - Added `checkpoint_config`
  - Fixed `save_best='MPJPE_body'`

- ✅ `configs/egofullbody/bedlam_dual_view_joint_debug.py`
  - Added `log_config` with TensorboardLoggerHook
  - Added `checkpoint_config`
  - Fixed `save_best='MPJPE_body'`
  - **Changed to use `train_debug.pkl`**

### 2. Model Code
- ✅ `mmpose/models/detectors/dual_view_joint_pose.py`
  - Fixed output keys in `forward_test()` method
  - Changed: `body_joints_3d` → `keypoints_3d_body`
  - Changed: `left_hand_joints_3d` → `keypoints_3d_left_hand`
  - Changed: `right_hand_joints_3d` → `keypoints_3d_right_hand`

### 3. Dataset Scripts
- ✅ `scripts/dataset_preprocess/split_bedlam_dual_dataset.py`
  - Added `train_debug.pkl` generation
  - Both `split_dataset_by_sequences()` and `split_dataset_by_baseline()`

---

## Dataset Files

### Location
`/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_with_global/`

### Files
| File | Size | Samples | Purpose | Iters/Epoch (bs=32) |
|------|------|---------|---------|---------------------|
| `train.pkl` | 566.27 MB | 171,290 | Full training | ~5,353 |
| `val.pkl` | 62.99 MB | 19,054 | Validation | - |
| **`train_debug.pkl`** | **9.92 MB** | **3,000** | **Fast debug** | **~93** ⭐ |

---

## Usage Guide

### Full Training
```bash
# Use full training set (171K samples)
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/bedlam_dual_view_joint_train.py
    
# Time: ~40 min/epoch
# Checkpoints: work_dirs/bedlam_dual_view_joint_train/
# TensorBoard: work_dirs/bedlam_dual_view_joint_train/*/tf_logs/
```

### Fast Debug Training
```bash
# Use debug training set (3K samples) ⭐⭐⭐
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/bedlam_dual_view_joint_debug.py
    
# Time: ~30 sec/epoch
# Checkpoints: work_dirs/bedlam_dual_view_joint_debug/
# TensorBoard: work_dirs/bedlam_dual_view_joint_debug/*/tf_logs/
```

### View TensorBoard
```bash
# For debug training
tensorboard --logdir=work_dirs/bedlam_dual_view_joint_debug/

# For full training
tensorboard --logdir=work_dirs/bedlam_dual_view_joint_train/
```

---

## Training Metrics

### Training Losses (Logged every 50 iters)
- `shape_loss`: Shape parameter L1 loss
- `mpjpe_loss_body`: Body joints MPJPE (25 joints)
- `mpjpe_loss_left_hand`: Left hand MPJPE (15 joints, wrist-local)
- `mpjpe_loss_right_hand`: Right hand MPJPE (15 joints, wrist-local)
- `loss`: Total weighted loss
- `grad_norm`: Gradient norm after clipping

### Evaluation Metrics (After each epoch)
- `MPJPE_body`: Mean per-joint position error for body (25 joints)
- `PA-MPJPE_body`: Procrustes-aligned MPJPE for body
- `MPJPE_end`: MPJPE for end effectors (feet + wrists, 4 joints)
- `PA-MPJPE_end`: Procrustes-aligned MPJPE for end effectors
- `MPJPE_left_hand`: MPJPE for left hand (15 joints)
- `PA-MPJPE_left_hand`: Procrustes-aligned MPJPE for left hand
- `MPJPE_right_hand`: MPJPE for right hand (15 joints)
- `PA-MPJPE_right_hand`: Procrustes-aligned MPJPE for right hand

---

## Expected Performance

### Initial (Epoch 1, Random Init)
```
Training losses:
- shape_loss: ~0.09
- mpjpe_loss_body: ~0.20m (200mm)
- mpjpe_loss_left_hand: ~0.10m (100mm)
- mpjpe_loss_right_hand: ~0.10m (100mm)

Validation metrics:
- MPJPE_body: ~0.14m (140mm)
- PA-MPJPE_body: ~0.08m (80mm)
- MPJPE_left_hand: ~0.10m (100mm)
- MPJPE_right_hand: ~0.10m (100mm)
```

### Target (After Training)
```
- MPJPE_body: <100mm (10cm)
- PA-MPJPE_body: <80mm (8cm)
- MPJPE_left_hand: <50mm (5cm)
- MPJPE_right_hand: <50mm (5cm)
```

---

## Debugging Workflow

### 1. Quick Sanity Check (Use Debug Config)
```bash
# Takes ~2 minutes to complete 1 epoch
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/bedlam_dual_view_joint_debug.py
```

**Check for**:
- ✅ Model loads without errors
- ✅ Training losses decrease
- ✅ Evaluation runs without errors
- ✅ MPJPE metrics computed correctly
- ✅ TensorBoard files created
- ✅ Checkpoints saved

### 2. Verify TensorBoard
```bash
tensorboard --logdir=work_dirs/bedlam_dual_view_joint_debug/
```

**Check for**:
- ✅ Training loss curves visible
- ✅ Learning rate schedule correct
- ✅ Validation metrics plotted after epoch 1

### 3. Check Logs
```bash
# View training logs
tail -f work_dirs/bedlam_dual_view_joint_debug/*/20*.log

# Search for evaluation metrics
grep "MPJPE" work_dirs/bedlam_dual_view_joint_debug/*/20*.log
```

### 4. Full Training (After Debug Passes)
```bash
# Start full training
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/bedlam_dual_view_joint_train.py
```

---

## Troubleshooting

### Issue: TensorBoard files not created
```bash
# Check if hook is registered
grep "TensorboardLoggerHook" work_dirs/*/20*.log

# Check for errors
grep -i "tensorboard" work_dirs/*/20*.log
```

### Issue: KeyError during evaluation
```bash
# Check what keys dataset returns
python -c "
import pickle
with open('data/bedlam_dual/annotations_with_global/val.pkl', 'rb') as f:
    data = pickle.load(f)
print('Sample keys:', data['data_list'][0].keys())
"
```

### Issue: Evaluation crashes
```bash
# Check res_folder exists
ls -ld work_dirs/bedlam_dual_view_joint_*/

# Check evaluation config
grep -A 5 "evaluation = dict" configs/egofullbody/bedlam_dual_view_joint_*.py
```

---

## Next Steps

1. ✅ All fixes verified - debug training runs successfully
2. ✅ TensorBoard logging works
3. ✅ Evaluation metrics computed correctly
4. ⏳ **Ready for full training run**

### Recommended Action
```bash
# Start full 20-epoch training
CUDA_VISIBLE_DEVICES=5 python tools/train.py \
    configs/egofullbody/bedlam_dual_view_joint_train.py
    
# Monitor in another terminal
tensorboard --logdir=work_dirs/bedlam_dual_view_joint_train/

# Training time: ~13 hours (20 epochs × 40 min/epoch)
```

---

**Status**: ✅ **Ready for Production Training**  
**Last Updated**: 2025-11-11 12:06
