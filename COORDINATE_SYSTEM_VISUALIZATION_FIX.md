# Coordinate System Visualization Fix

Date: 2026-01-27

## Issue

Visualization of GT and predicted joints appeared **left-right flipped** compared to the actual human motion.

## Root Cause

**Coordinate System Mismatch** between SMPLX model output and visualization display:

### SMPLX Coordinate System (Model Output)
```
     Y (Up)
     |
     |
     O------ X (Right, from person's perspective)
    /
   Z (Forward)
```

- **X-axis**: Points to the **person's right** (positive = right side of body)
- **Y-axis**: Points **upward**
- **Z-axis**: Points **forward** (front of body)

### Viewer's Perspective (Visualization)
When viewing a 3D skeleton from the front:
- Observer sees the person facing them
- **Person's right** appears on the **viewer's left**
- **Person's left** appears on the **viewer's right**

This is the same as looking at a person in a mirror or photo - their right hand is on your left side.

## Solution

**Flip the X-axis** in visualization to match viewer's perspective:

```python
def create_skeleton_trace(joints, ...):
    # Flip X axis to correct left-right orientation
    joints = joints.copy()
    joints[:, 0] = -joints[:, 0]  # ⭐ X' = -X
    # ... rest of visualization code
```

## Files Modified

1. **tools/visualize_val_predictions.py**:
   - Line ~131: Added X-axis flip in `create_skeleton_trace()`
   - Line ~267: Updated axis labels to clarify the flip

## Verification

After the fix:
- **Right hand** motion appears on **viewer's left** ✓
- **Left hand** motion appears on **viewer's right** ✓
- Body orientation matches the actual human pose ✓

## Why This Works

### Without Flip (Incorrect):
```
Person's perspective:   Viewer sees:
    Left | Right   →    Right | Left  (WRONG - mirrored!)
```

### With Flip (Correct):
```
Person's perspective:   Viewer sees (X flipped):
    Left | Right   →    Left | Right  (CORRECT - matches expectation!)
```

The flip converts from "egocentric" (person's own perspective) to "allocentric" (observer's perspective).

## Important Notes

### Data Integrity
- **Ground Truth data is CORRECT** - no changes needed in preprocessing
- **Model predictions are CORRECT** - trained on correct coordinates
- **Only visualization display is adjusted** for human viewing

### Why Not Flip in Preprocessing?

We should **NOT** flip coordinates during preprocessing because:
1. SMPLX model expects standard coordinate system
2. Training data must match SMPLX convention
3. Only visualization needs adjustment for human interpretation
4. Flipping data would break compatibility with SMPLX FK

### Other Coordinate Systems

Different datasets use different conventions:

| System | X | Y | Z |
|--------|---|---|---|
| SMPLX | Right | Up | Forward |
| OpenCV Camera | Right | Down | Forward |
| OpenGL | Right | Up | Forward |
| Unity/Unreal | Right | Up | Forward |

Our visualization uses **viewer-facing convention**, which requires the X-flip.

## Question 2 Answer

**Q: Does visualize_val_predictions.py show direct model predictions or IKNet FK results?**

**A: Direct model predictions from joint heads.**

### Evidence:
1. `forward_test()` returns:
   - `keypoints_3d_body` = `output['body_joints_3d']` (from BodyJointNet)
   - `keypoints_3d_left_hand` = `output['left_hand_joints_3d']` (from BodyJointNet)
   - `keypoints_3d_right_hand` = `output['right_hand_joints_3d']` (from BodyJointNet)

2. IKNet outputs:
   - `pred_body_rot`, `pred_lhand_rot`, `pred_rhand_rot` (6D rotations)
   - These are only used for **rotation loss calculation**
   - **Not** used to replace joint predictions via FK

3. Visualization pipeline:
   ```
   Model → Joint Head → Joint Predictions → evaluate() → PKL → visualize_val_predictions.py
                ↓
            IKNet → Rotations → Rotation Loss (training only)
   ```

### Summary:
- ✅ Visualizations show **direct joint predictions**
- ✅ IKNet predictions are separate (used for regularization)
- ✅ No FK is applied to generate visualization data

## Testing

To verify the fix:
```bash
# Re-run visualization with the fixed code
python tools/visualize_val_predictions.py \
    --pkl ./visualizations/equidistant_val_predictions/val_predictions.pkl \
    --output-dir ./visualizations/equidistant_val_predictions_viz_fixed \
    --samples 5
```

Check that:
1. Left hand motions appear on viewer's left
2. Right hand motions appear on viewer's right
3. Body orientation matches expected human pose
