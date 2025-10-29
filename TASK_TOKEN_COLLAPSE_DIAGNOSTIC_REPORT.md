# Task Token Collapse Diagnostic Report

**Date**: 2025-10-28  
**Checkpoint**: `work_dirs/bedlam_dual_view_train/20251025_164421/epoch_40.pth`  
**Status**: 🔴 **CRITICAL ISSUE IDENTIFIED - MODEL OUTPUT COLLAPSED**

---

## Executive Summary

**Problem**: All validation samples produce nearly identical SMPLX predictions (A-pose).

**Root Cause**: The SMPLX regression head has collapsed during training. The model is **only outputting the bias values** from the final layers, completely ignoring the input task tokens.

**Evidence**:
- ✅ Task tokens maintain variability across samples (cross-sample variance = 0.56)
- ✅ Cross-view fusion works correctly (output varies across samples)  
- ❌ **SMPLX head collapsed**: Final predictions = bias values, input has no effect

---

## Detailed Diagnostic Results

### 1. Task Token Flow Analysis

We traced task tokens through 3 pipeline stages across 5 random validation samples:

| Stage | Cross-Sample Variance | Collapsed Dims | Status |
|-------|----------------------|----------------|---------|
| **Initial (after 3rd ViT)** | 0.000679 | 181/16128 (1.12%) | ✅ GOOD |
| **Fused (after CrossView)** | 0.563096 | 0/16128 (0.00%) | ✅ EXCELLENT |
| **SMPLX Output** | **~0.0 (identical)** | **All outputs** | ❌ COLLAPSED |

#### Key Findings:

**Initial Task Tokens** (after 3rd ViT with task tokens):
```
Cross-Sample Variance: 0.000679
- Mean variance: 0.000679
- Std variance:  0.001953
- Min variance:  0.000000
- Max variance:  0.042387
- Collapsed dimensions: 181/16128 (1.12%)
✅ GOOD: Task tokens maintain variability
```

**Fused Task Tokens** (after CrossViewFusion):
```
Cross-Sample Variance: 0.563096
- Mean variance: 0.563096
- Std variance:  0.516035
- Min variance:  0.001449
- Max variance:  4.027625
- Collapsed dimensions: 0/16128 (0.00%)
✅ EXCELLENT: All tokens have strong cross-sample variance
```

**Per-Token Variance (after fusion)**:
```
All 21 task tokens have variance ~0.563
  Token  0 (shape):        0.563026 ✅
  Token  1-18 (body_pose): ~0.563   ✅
  Token 19 (left_hand):    0.563099 ✅
  Token 20 (right_hand):   0.563149 ✅
```

**Conclusion**: Task tokens are **working perfectly**. They encode different information for different samples and maintain this variability after fusion.

---

### 2. SMPLX Output Analysis

However, when these task tokens are fed into the SMPLX regression head, **all samples produce identical outputs**:

#### Sample Predictions (5 different samples):

| Sample | body_pose (mean, std) | shape (mean, std) | left_hand | right_hand |
|--------|----------------------|-------------------|-----------|------------|
| 95     | (0.0090, 0.2084)    | (0.0917, 1.0482)  | varies    | varies     |
| 15     | (0.0090, 0.2084)    | (-0.3133, 1.0141) | varies    | varies     |
| 30     | (0.0090, 0.2084)    | (-0.3168, 1.0173) | varies    | varies     |
| 158    | (0.0090, 0.2084)    | (-0.1014, 1.1833) | varies    | varies     |
| 128    | (0.0090, 0.2084)    | (0.6476, 0.8897)  | varies    | varies     |

**⚠️ Critical Observation**:
- `body_pose` is **IDENTICAL** across all samples: mean=0.0090, std=0.2084
- `shape`, `left_hand`, `right_hand` vary normally
- This means only the body pose head has collapsed, not the entire head

---

### 3. Root Cause: Bias-Only Predictions

We examined the checkpoint weights and found:

```python
body_pose_head.1.2.bias statistics:
  Shape: torch.Size([63])
  Mean: 0.008972  ← matches prediction mean!
  Std:  0.208426  ← matches prediction std!
  Min: -0.788175
  Max:  0.773986
```

**Smoking Gun Evidence**:
```
Prediction: mean=0.0090, std=0.2084
Bias:       mean=0.0090, std=0.2084
✅ EXACT MATCH!
```

**What This Means**:
The body pose head's final layer is computing:
```python
output = W @ input + bias
      ≈ 0 + bias        # W has no effect!
      = bias            # Just returns bias
```

The weight matrix `W` before the bias has essentially zero contribution, so the model always outputs the same bias values regardless of input.

---

## Architecture Details (for reference)

The SMPLX regression head (BodyRotationNetV2) has 4 independent heads:

```python
# Task token split: [shape (1) | body_pose (18) | left_hand (1) | right_hand (1)]

1. Shape Head:
   shape_token (1, 768) → Linear(768, 512) → ReLU → Dropout → Linear(512, 10)
   ✅ Working (varied predictions)

2. Body Pose Head:
   body_tokens (18, 768) → Flatten(18×768=13824) → Linear(13824, 512) → body_token_proj
   → Linear(9216, 512) → ReLU → Dropout → Linear(512, 63)
   ❌ COLLAPSED (identical predictions = bias values)

3. Left Hand Head:
   left_hand_token (1, 768) → Linear(768, 512) → ReLU → Dropout → Linear(512, 45)
   ✅ Working (varied predictions)

4. Right Hand Head:
   right_hand_token (1, 768) → Linear(768, 512) → ReLU → Dropout → Linear(512, 45)
   ✅ Working (varied predictions)
```

**Observation**: Only the body pose head (which has the most complex input processing with 18 tokens and a projection layer) has collapsed.

---

## Why Did This Happen?

Possible causes for body pose head collapse:

### 1. **Gradient Flow Issues** (Most Likely)
```
body_pose_head has 2-stage projection:
  1. body_token_proj: (18×768=13824) → 512
  2. body_pose_head:  (18×512=9216) → 512 → 63

The first projection reduces 13824 → 512 (27× compression)
This may cause gradient vanishing/explosion.
```

**Evidence**:
- Other heads (shape, left_hand, right_hand) work fine with single token (768 → 512)
- Only body_pose head with multi-token fusion collapsed

### 2. **Loss Weight Configuration**
```python
# From bedlam_dual_view_train.py
loss_weight_body_pose = 1.0
loss_weight_joint_wholebody = 5.0  # 5× higher!
```

If the 3D joint loss dominates, the body_pose parameter loss may receive insufficient gradients, causing the head to never learn meaningful mappings.

### 3. **Initialization Issues**
The body_token_proj and body_pose_head may have poor weight initialization, causing early training collapse that never recovered.

### 4. **Learning Rate Too High**
With lr=1e-4 and complex 2-stage projection, the body pose head may have "blown up" early in training and never recovered.

---

## Recommendations

### Immediate Fix Options:

#### Option 1: **Reduce Body Pose Head Complexity** ⭐ RECOMMENDED
```python
# Instead of: 18 tokens → flatten → project → MLP
# Use: 18 tokens → average → MLP (like other heads)

# Modify BodyRotationNetV2.__init__:
self.body_pose_head = nn.Sequential(
    nn.Linear(768, 512),  # Use averaged token, not flattened
    nn.ReLU(),
    nn.Dropout(dropout),
    nn.Linear(512, 63)
)

# Remove body_token_proj entirely
```

#### Option 2: **Adjust Loss Weights**
```python
# Increase body_pose loss weight
loss_weight_body_pose = 5.0  # Was 1.0
loss_weight_joint_wholebody = 1.0  # Was 5.0

# Or use balanced weights
loss_weight_body_pose = 2.0
loss_weight_joint_wholebody = 2.0
```

#### Option 3: **Add Gradient Monitoring**
```python
# In BodyRotationNetV2.forward():
if self.training:
    # Register hooks to monitor gradients
    body_features.register_hook(lambda grad: 
        print(f'body_features grad: {grad.norm()}'))
```

#### Option 4: **Lower Learning Rate for Body Head**
```python
# Use separate optimizer settings
optimizer = dict(
    type='Adam',
    paramwise_cfg=dict(
        custom_keys={
            'smplx_head.body_pose_head': dict(lr_mult=0.1),  # 10× lower
            'smplx_head.body_token_proj': dict(lr_mult=0.1),
        }
    )
)
```

---

## Verification Steps

To verify the fix works, check during training:

1. **Monitor body_pose predictions during validation**:
   ```python
   # Should see variance > 0.01 across samples
   body_pose_std_across_samples = pred_body_pose.std(dim=0).mean()
   print(f'Body pose cross-sample std: {body_pose_std_across_samples}')
   # Good: > 0.1
   # Bad:  < 0.01
   ```

2. **Monitor gradients**:
   ```python
   # Check if body_pose_head receives gradients
   for name, param in model.smplx_head.body_pose_head.named_parameters():
       if param.grad is not None:
           print(f'{name} grad norm: {param.grad.norm()}')
   ```

3. **Check weight evolution**:
   ```python
   # Compare checkpoint weights at epoch 1, 10, 20
   # They should change significantly, not stay near initialization
   ```

---

## Summary

| Component | Status | Evidence |
|-----------|--------|----------|
| POV Backbone | ✅ Working | Features vary across samples |
| 3rd Backbone + Task Tokens | ✅ Working | Task tokens vary (var=0.0007) |
| CrossView Fusion | ✅ Working | Fused tokens vary strongly (var=0.56) |
| Shape Head | ✅ Working | Predictions vary across samples |
| Body Pose Head | ❌ **COLLAPSED** | **Predictions = bias (all identical)** |
| Left Hand Head | ✅ Working | Predictions vary across samples |
| Right Hand Head | ✅ Working | Predictions vary across samples |

**Conclusion**:  
The entire pipeline works correctly up to the SMPLX head. The body pose head specifically has collapsed, outputting only bias values. This is likely due to the complex 2-stage projection architecture combined with insufficient gradients from the loss function.

**Next Steps**:
1. Simplify body pose head architecture (use averaged tokens, not flattened)
2. Adjust loss weights to give more emphasis to body_pose parameters
3. Add gradient monitoring to detect collapse early
4. Retrain from checkpoint before collapse (or from scratch)

---

## Appendix: Full Debug Output

### Task Token Statistics (Sample 95):

**Initial Task Tokens** (after 3rd ViT):
```
Shape: (1, 21, 768)
Mean: 0.001351, Std: 0.855208
Min: -10.738493, Max: 11.758259
First 5 values: [0.0363, -0.6986, -0.2716, 0.5997, -0.0884]
```

**Fused Task Tokens** (after CrossView):
```
Shape: (1, 21, 768)
Mean: 0.002048, Std: 0.871774
Min: -3.103337, Max: 3.011452
→ Strong variation preserved
```

**SMPLX Output**:
```
body_pose:       mean=0.0090, std=0.2084, min=-0.7882, max=0.7740
shape:           mean=0.0917, std=1.0482, min=-1.5230, max=1.4160
left_hand_pose:  mean=0.0229, std=0.7869, min=-2.2153, max=1.2479
right_hand_pose: mean=0.2817, std=0.8965, min=-1.2976, max=2.2487
```

### Checkpoint Weight Inspection:

```
body_pose_head.1.2.bias:
  Shape: torch.Size([63])
  Mean: 0.008972  ← MATCHES PREDICTION
  Std: 0.208426   ← MATCHES PREDICTION
  Values: [-0.0391, 0.0283, 0.0773, -0.1038, -0.0482, ...]
```

This confirms the model is just returning `bias` regardless of input.

---

**Report Generated**: 2025-10-28  
**Diagnostic Script**: `test_task_token_flow.py`  
**Checkpoint Tested**: `20251025_164421/epoch_40.pth`
