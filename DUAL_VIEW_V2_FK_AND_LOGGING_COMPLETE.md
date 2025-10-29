# Dual-View V2 Complete Implementation Summary

## Overview
Complete implementation of the 4-heads architecture with SMPLX FK consistency, TensorBoard logging, and validation loss recording.

---

## 1. SMPLX FK Consistency Fixes ✅

### 1.1 Fixed `mmpose/utils/smplx_utils.py`

#### Issue 1: Wrong Mo2Cap2 Joint Mapping
**Problem:** Used sequential indices [0,1,2,3,4,5,6,7,8,9,12,15,16,17,18] instead of actual SMPLX mapping
**Fix:** Updated to correct mapping [12,17,19,21,16,18,20,2,5,8,11,1,4,7,10]

```python
# CORRECT mapping (matches preprocessing):
mo2cap2_from_smplx_mapping = [
    12,  # neck
    17,  # right_shoulder
    19,  # right_elbow
    21,  # right_wrist
    16,  # left_shoulder
    18,  # left_elbow
    20,  # left_wrist
    2,   # right_hip
    5,   # right_knee
    8,   # right_ankle
    11,  # right_foot
    1,   # left_hip
    4,   # left_knee
    7,   # left_ankle
    10,  # left_foot
]
```

#### Issue 2: Missing Pelvis Localization
**Problem:** FK returns global coordinates, but GT is in local coordinates (pelvis at origin)
**Fix:** Added pelvis subtraction to both `extract_mo2cap2_joints()` and `extract_wholebody_joints()`

```python
def extract_mo2cap2_joints(joints_3d):
    """Extract 15 Mo2Cap2 joints from SMPLX 127 joints (local coordinates)"""
    # Extract joints
    mo2cap2_joints = joints_3d[:, mo2cap2_from_smplx_mapping, :]
    
    # Localize: pelvis at origin (matches preprocessing)
    pelvis_pos = joints_3d[:, 0:1, :]  # (B, 1, 3)
    mo2cap2_joints = mo2cap2_joints - pelvis_pos
    
    return mo2cap2_joints  # (B, 15, 3)

def extract_wholebody_joints(joints_3d):
    """Extract first 55 wholebody joints from SMPLX 127 joints (local coordinates)"""
    wholebody_joints = joints_3d[:, :55, :]
    
    # Localize: pelvis at origin (matches preprocessing)
    pelvis_pos = joints_3d[:, 0:1, :]  # (B, 1, 3)
    wholebody_joints = wholebody_joints - pelvis_pos
    
    return wholebody_joints  # (B, 55, 3)
```

#### Issue 3: Hand Poses Not Used in FK
**Problem:** SMPLX FK only used body_pose, global_orient, betas. Hand joint positions were incorrect.
**Fix:** Updated `SMPLXForwardKinematics.forward()` to accept and use `left_hand_pose` and `right_hand_pose`

```python
def forward(self, body_pose, global_orient, betas, left_hand_pose=None, right_hand_pose=None):
    """
    Args:
        body_pose (Tensor): (B, 63)
        global_orient (Tensor): (B, 3)
        betas (Tensor): (B, 10)
        left_hand_pose (Tensor, optional): (B, 45). Default: zeros
        right_hand_pose (Tensor, optional): (B, 45). Default: zeros
    """
    # Prepare hand poses (use zeros if not provided)
    if left_hand_pose is None:
        left_hand_pose = torch.zeros(batch_size, 45, device=self.device)
    if right_hand_pose is None:
        right_hand_pose = torch.zeros(batch_size, 45, device=self.device)
    
    # FK with all parameters
    output = self.smplx_model(
        body_pose=body_pose,
        global_orient=global_orient,
        betas=betas,
        left_hand_pose=left_hand_pose,
        right_hand_pose=right_hand_pose,
        ...
    )
```

### 1.2 Updated `mmpose/models/heads/body_rotation_net_v2.py`

**Change:** Pass predicted hand poses to SMPLX FK

```python
# Before: Only body params
pred_joints_3d = self.smplx_fk(
    body_pose=smplx_params_full['body_pose'],
    global_orient=smplx_params_full['global_orient'],
    betas=smplx_params_full['betas'],
)

# After: All params including hands
pred_joints_3d = self.smplx_fk(
    body_pose=smplx_params_full['body_pose'],
    global_orient=smplx_params_full['global_orient'],
    betas=smplx_params_full['betas'],
    left_hand_pose=smplx_params_full['left_hand_pose'],  # ✅ NEW
    right_hand_pose=smplx_params_full['right_hand_pose'],  # ✅ NEW
)
```

**Result:** Hand joint positions now correctly computed from predicted hand poses.

---

## 2. TensorBoard Logging ✅

### 2.1 Training Losses (Automatic)

**Already working!** MMPose automatically logs all losses from `log_vars` to TensorBoard.

**Where it happens:**
- `DualViewPose.train_step()` returns `log_vars` with all 7 losses
- `BodyRotationNetV2.get_loss()` returns dictionary with:
  - `root_pose_loss`
  - `body_pose_loss`
  - `shape_loss`
  - `left_hand_pose_loss`
  - `right_hand_pose_loss`
  - `mpjpe_loss_mo2cap2`
  - `mpjpe_loss_wholebody`
- MMCVRunner + TensorboardLoggerHook automatically logs all keys to TensorBoard

**TensorBoard paths:**
- Training: `train/root_pose_loss`, `train/body_pose_loss`, etc.
- Logged every 50 iterations (configured in `log_config`)

### 2.2 Validation Losses (NEW Implementation)

**Created:** `mmpose/core/evaluation/eval_loss_hook.py`

```python
class EvalLossHook(Hook):
    """
    Hook to compute validation losses during evaluation.
    
    Features:
    1. Runs after each training epoch (or iteration)
    2. Sets model to eval mode
    3. Iterates through validation set
    4. Computes all losses (return_loss=True)
    5. Averages across batches
    6. Logs to TensorBoard with 'val/' prefix
    """
    
    def after_train_epoch(self, runner):
        """Compute validation losses after each training epoch."""
        if not self._should_evaluate(runner):
            return
        
        model = runner.model.module if is_module_wrapper(runner.model) else runner.model
        model.eval()
        
        # Accumulate losses across batches
        loss_accum = {}
        num_batches = 0
        
        with torch.no_grad():
            for data_batch in self.dataloader:
                # Forward pass with loss computation
                losses = model(
                    pov_img, third_img,
                    target=target,
                    target_weight=target_weight,
                    img_metas=img_metas,
                    return_loss=True
                )
                
                # Accumulate each loss
                for loss_name, loss_value in losses.items():
                    if loss_name not in loss_accum:
                        loss_accum[loss_name] = 0.0
                    loss_accum[loss_name] += loss_value.item()
                
                num_batches += 1
        
        # Average and log
        avg_losses = {k: v / num_batches for k, v in loss_accum.items()}
        for loss_name, loss_value in avg_losses.items():
            runner.log_buffer.output[f'val/{loss_name}'] = loss_value
        
        model.train()
```

**Integration:** Updated `mmpose/apis/train.py`

```python
# Register validation loss hook if compute_loss is enabled
from mmpose.core import EvalLossHook
if eval_cfg.get('compute_loss', False):
    eval_loss_interval = eval_cfg.get('interval', 1)
    eval_loss_hook = EvalLossHook(val_dataloader, interval=eval_loss_interval)
    runner.register_hook(eval_loss_hook, priority='LOW')
```

**TensorBoard paths:**
- Validation: `val/root_pose_loss`, `val/body_pose_loss`, etc.
- Logged every 1 epoch (configured in `evaluation.interval`)

---

## 3. Configuration Updates

### 3.1 Enable Validation Loss Computation

**File:** `configs/egofullbody/bedlam_dual_view_train.py`

```python
evaluation = dict(
    res_folder='./work_dirs/bedlam_dual_view_train',
    interval=1,  # Evaluate every 1 epoch
    metric=['mpjpe', 'pa-mpjpe'],
    compute_loss=True,  # ✅ NEW: Compute and log all losses on validation set
)
```

### 3.2 TensorBoard Already Configured

```python
log_config = dict(
    interval=50,  # Log every 50 iterations
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')  # ✅ Already enabled
    ])
```

---

## 4. Complete Loss Monitoring

### 4.1 Training Losses (Every 50 iterations)

| Loss Name | Description | TensorBoard Key |
|-----------|-------------|-----------------|
| root_pose_loss | Root orientation (3 params) | `train/root_pose_loss` |
| body_pose_loss | Body pose (63 params) | `train/body_pose_loss` |
| shape_loss | Shape (10 params) | `train/shape_loss` |
| left_hand_pose_loss | Left hand (45 params) | `train/left_hand_pose_loss` |
| right_hand_pose_loss | Right hand (45 params) | `train/right_hand_pose_loss` |
| mpjpe_loss_mo2cap2 | 15-joint 3D error | `train/mpjpe_loss_mo2cap2` |
| mpjpe_loss_wholebody | 55-joint 3D error | `train/mpjpe_loss_wholebody` |
| loss | Total weighted loss | `train/loss` |

### 4.2 Validation Losses (Every 1 epoch)

| Loss Name | Description | TensorBoard Key |
|-----------|-------------|-----------------|
| root_pose_loss | Root orientation | `val/root_pose_loss` |
| body_pose_loss | Body pose | `val/body_pose_loss` |
| shape_loss | Shape | `val/shape_loss` |
| left_hand_pose_loss | Left hand | `val/left_hand_pose_loss` |
| right_hand_pose_loss | Right hand | `val/right_hand_pose_loss` |
| mpjpe_loss_mo2cap2 | 15-joint 3D error | `val/mpjpe_loss_mo2cap2` |
| mpjpe_loss_wholebody | 55-joint 3D error | `val/mpjpe_loss_wholebody` |

### 4.3 Validation Metrics (Every 1 epoch)

| Metric | Description | TensorBoard Key |
|--------|-------------|-----------------|
| MPJPE | Mean per-joint position error | `val/MPJPE` |
| PA-MPJPE | Procrustes-aligned MPJPE | `val/PA-MPJPE` |

---

## 5. Files Modified

### Core Implementation
1. ✅ `mmpose/utils/smplx_utils.py`
   - Fixed mo2cap2 mapping
   - Added pelvis localization
   - Added hand pose support to FK

2. ✅ `mmpose/models/heads/body_rotation_net_v2.py`
   - Pass hand poses to FK

3. ✅ `mmpose/core/evaluation/eval_loss_hook.py` (NEW)
   - Validation loss computation hook

4. ✅ `mmpose/core/evaluation/__init__.py`
   - Export EvalLossHook

5. ✅ `mmpose/apis/train.py`
   - Register EvalLossHook

6. ✅ `configs/egofullbody/bedlam_dual_view_train.py`
   - Enable `compute_loss=True`

---

## 6. Testing

### 6.1 Verify Config
```bash
cd /home/boyang_intern/VR_fullbody
python -c "from mmcv import Config; cfg = Config.fromfile('configs/egofullbody/bedlam_dual_view_train.py'); print(f'compute_loss: {cfg.evaluation.get(\"compute_loss\", False)}')"
```

Expected output:
```
compute_loss: True
```

### 6.2 Check TensorBoard
```bash
tensorboard --logdir=./work_dirs/bedlam_dual_view_train --port=6006
```

Expected logs:
- Training: `train/root_pose_loss`, `train/body_pose_loss`, etc.
- Validation: `val/root_pose_loss`, `val/body_pose_loss`, etc.

---

## 7. Summary

### ✅ Completed
1. **SMPLX FK Consistency:**
   - Fixed mo2cap2 joint mapping [12,17,19,21,16,18,20,2,5,8,11,1,4,7,10]
   - Added pelvis localization to both mo2cap2 and wholebody
   - Added hand pose support to FK
   - Now fully consistent with preprocessing

2. **TensorBoard Logging:**
   - Training losses: Automatic via log_vars (already working)
   - Validation losses: New EvalLossHook implementation
   - All 7 losses logged separately
   - Both train/ and val/ prefixes

3. **Validation Loss Recording:**
   - New EvalLossHook class
   - Computes all losses on validation set
   - Logs to TensorBoard every epoch
   - Logs to text logs

4. **Configuration:**
   - Added `compute_loss=True` to evaluation config
   - TensorBoard already enabled

### 📊 Complete Monitoring
- **7 training losses** logged every 50 iterations
- **7 validation losses** logged every 1 epoch
- **2 validation metrics** (MPJPE, PA-MPJPE) every 1 epoch
- All viewable in TensorBoard

### 🎯 Ready to Train!
The system is now fully configured with:
- Correct SMPLX FK (matches preprocessing exactly)
- Complete loss monitoring (train + val)
- TensorBoard visualization
- 4 independent heads architecture
- All loss weights configurable

---

## 8. Next Steps (Optional)

### Test Set Configuration
User mentioned: "我目前其实没有准备test集，我们就用val集=test集也ok吧"

**Option 1:** Reuse val dataset for test
```python
# In config:
data = dict(
    test=dict(
        type='BedlamDualDataset',
        ann_file='data/bedlam_dual/annotations/bedlam_dual_train_val.json',
        # Same as val set
    )
)
```

**Option 2:** Create test split later
- Current setup evaluates on val set every epoch
- Can add separate test evaluation after training completes

---

## Author
Generated: 2025-01-XX
Purpose: Document complete Dual-View V2 implementation with FK fixes and logging
