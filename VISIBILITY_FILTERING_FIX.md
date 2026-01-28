# Visibility Filtering Logic Fix (2026-01-24)

## Problem Identified

The visibility filtering logic was **incorrectly implemented** with a misunderstanding of requirements:

### ❌ Incorrect Implementation (Before)

1. **Dataset filtering**: `BedlamDualViewHandEquidistantDataset.load_annotations()` was discarding samples where both hands had visibility < 0.25
   - Result: Only 6 out of 283,225 samples were filtered (0.002%)
   - This was wrong - samples should NOT be discarded based on visibility

2. **Attention masking threshold**: `CrossViewFusion.forward()` was using threshold `< 1e-3` (0.001)
   - Result: Only completely invisible hands (visibility ≈ 0) were masked
   - This was too strict - should mask hands with visibility < 0.25

3. **Misleading statistics**: Log showed "283225 -> 283219 samples" suggesting almost no occlusion
   - Actual expectation: ~20-35% of hands should be occluded (especially in 3rd view)

### ✅ Correct Understanding (Now)

**Visibility filtering should control ATTENTION, not SAMPLE SELECTION:**

- Samples where hands are occluded should be **processed normally**
- When a hand has visibility < 0.25 in a view:
  - That view's **image tokens are masked out** in cross-view attention
  - The hand token only gets information from the visible view
  - Loss is masked for that hand (already implemented correctly)
- Samples are **never discarded** - model learns to handle occlusion

## Changes Made

### 1. Dataset (`bedlam_dual_view_hand_equidistant_dataset.py`)

**Removed sample filtering logic:**

```python
def load_annotations(self):
    """Load annotations without filtering.
    
    Note: visibility_threshold is NOT used to filter samples.
    Instead, it's passed to the model for attention masking and loss weighting.
    All samples are kept regardless of visibility - the model handles occlusion.
    """
    data_list = super().load_annotations()
    
    # Log visibility statistics for debugging (without filtering)
    if self.visibility_threshold is not None and not self.test_mode:
        low_vis_count = 0
        for item in data_list:
            # Count samples where BOTH hands have low visibility
            # ...
        print(f"   📊 Visibility stats: {low_vis_count}/{len(data_list)} samples have both hands "
              f"visibility < {self.visibility_threshold} (samples NOT filtered, used for attention masking)")
        
    return data_list
```

**Changes:**
- ❌ Removed: `if max_lh_vis >= threshold or max_rh_vis >= threshold: filtered_list.append(item)`
- ✅ Added: Statistics logging without filtering
- ✅ Clarified: All samples are kept, threshold used for attention only

### 2. Cross-View Fusion (`cross_view_fusion.py`)

**Made threshold configurable and updated masking logic:**

```python
def __init__(self,
             embed_dim=768,
             num_layers=3,
             num_heads=12,
             mlp_ratio=4.0,
             dropout=0.1,
             qkv_bias=True,
             use_view_embedding=True,
             norm_cfg=dict(type='LN', eps=1e-6),
             visibility_threshold=0.25,  # ⭐ NEW: Configurable threshold
             init_cfg=None):
    super().__init__(init_cfg=init_cfg)
    
    self.visibility_threshold = visibility_threshold  # ⭐ NEW
```

**Updated attention masking:**

```python
# Before: is_ego_occluded = (ego_visibility < 1e-3).view(B, 1)
# After:  is_ego_occluded = (ego_visibility < self.visibility_threshold).view(B, 1)

# 1. Ego Mask
if ego_visibility is not None:
    is_ego_occluded = (ego_visibility < self.visibility_threshold).view(B, 1)
    ego_mask = is_ego_occluded.expand(B, N_ego)

# 2. Third Mask
if third_visibility is not None:
    is_third_occluded = (third_visibility < self.visibility_threshold).view(B, 1)
    third_mask = is_third_occluded.expand(B, N_3rd)
```

**Impact:**
- Before: Only hands with visibility < 0.001 were masked (essentially never)
- After: Hands with visibility < 0.25 are masked from attention
- This properly handles partial occlusions

### 3. Config (`bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py`)

**Added visibility_threshold to fusion_neck config:**

```python
fusion_neck=dict(
    type='CrossViewFusion',
    embed_dim=768,
    num_layers=3,
    num_heads=12,
    mlp_ratio=4.0,
    dropout=0.1,
    use_view_embedding=True,
    visibility_threshold=0.25,  # ⭐ NEW: Mask attention for hands with visibility < 0.25
),
```

## How It Works Now

### Training Flow

1. **Dataset Loading** (`BedlamDualViewHandEquidistantDataset`)
   - Loads ALL samples (no filtering)
   - Logs visibility statistics for debugging
   - Passes visibility values through pipeline

2. **Cross-View Attention** (`CrossViewFusion`)
   - For each hand (left/right), receives visibility from both views:
     - `left_hand_vis_ego`, `left_hand_vis_3rd`
     - `right_hand_vis_ego`, `right_hand_vis_3rd`
   - If a view has visibility < 0.25:
     - **All image tokens from that view are masked** in attention
     - Only visible view's tokens contribute to hand token
   - Example: If left hand visibility in ego < 0.25 but 3rd ≥ 0.25:
     - Ego view tokens: MASKED (won't influence left hand token)
     - 3rd view tokens: VISIBLE (will influence left hand token)

3. **Loss Computation** (`BodyJointNetWithIKNetGender`)
   - Computes hand visibility mask: `max(vis_ego, vis_3rd) >= 0.25`
   - Masks loss for hands where BOTH views have low visibility
   - This was already correct before

## Expected Behavior After Fix

### Previous Log (Incorrect)
```
Visibility filtering: 283225 -> 283219 samples (threshold=0.25)
```
- Only 6 samples filtered (0.002%)
- Suggests almost no occlusion

### New Log (Correct)
```
📊 Visibility stats: XXXXX/283225 samples have both hands visibility < 0.25 
    (samples NOT filtered, used for attention masking)
```
- Expected: 20-35% of samples have significant occlusion
- All samples are kept and processed
- Attention masking handles occlusion dynamically

## Why This Fix Is Important

1. **More Training Data**: No samples are wasted, model sees all scenarios including occlusions

2. **Better Occlusion Handling**: Model learns to:
   - Fuse information when both views are visible
   - Rely on single view when one is occluded
   - Handle partial visibility gracefully

3. **Realistic Behavior**: Matches actual usage where:
   - Hands are frequently partially occluded
   - Model must work with incomplete information
   - View-specific masking is more flexible than sample filtering

4. **Correct Statistics**: Will now properly report how many samples have occlusion

## Testing Recommendations

1. **Check new visibility statistics**: 
   - Run training and verify the percentage of low-visibility samples
   - Should be much higher than 0.002%

2. **Monitor attention masking**:
   - Log how often ego vs 3rd view is masked
   - Should see asymmetry (3rd view more occluded for hands)

3. **Validate performance**:
   - Model should better handle occluded hands
   - Validation metrics for occluded cases should improve

## Files Modified

1. `mmpose/datasets/datasets/egocentric/bedlam_dual_view_hand_equidistant_dataset.py`
   - Removed sample filtering in `load_annotations()`
   - Added visibility statistics logging

2. `mmpose/models/necks/cross_view_fusion.py`
   - Added `visibility_threshold` parameter to `__init__()`
   - Updated attention masking to use configurable threshold

3. `configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py`
   - Added `visibility_threshold=0.25` to fusion_neck config

4. `TODO_list.md`
   - Updated documentation to reflect correct implementation

## Summary

The visibility filtering logic has been corrected from **sample filtering** to **attention masking**:

- ❌ Before: Discard samples → Wrong approach, wastes data
- ✅ After: Mask attention → Correct approach, handles occlusion dynamically

This aligns with the original design intent: use visibility to control **which view's information** is used in cross-view fusion, not to filter out training samples.
