# BEDLAM Dual-View Verification Results

**Date**: 2025-10-19  
**Purpose**: Verification of critical TODOs before model implementation

---

## ✅ Verification Summary

All 4 TODOs have been verified and the implementation plan has been updated accordingly.

---

## 📊 Verification Details

### TODO #1: Image Resolution ✅ VERIFIED

**Question**: Do POV and 3rd images have different resolutions?

**Answer**: **YES - CONFIRMED DIFFERENT**

**Verification Method**:
```bash
python -c "import cv2; import os; ..."
```

**Results**:
- **POV images**: `1024 × 1024` (square, fisheye format)
  - Example: `seq_000404_frame_0023_ego.png: (1024, 1024, 3)`
  
- **3rd images**: `1280 × 720` (16:9 ratio, wide-angle format)
  - Example: `seq_000139_frame_0185_3rd.png: (720, 1280, 3)`

**Impact on Pipeline**:
- POV stream needs fisheye undistortion from 1024×1024
- 3rd stream needs direct resize from 1280×720
- Both resize to 256×256 before ViT to ensure token dimension consistency

---

### TODO #2: SMPLX Parameters Structure ✅ VERIFIED

**Question**: What is the structure of SMPLX parameters in NPZ GT files?

**Answer**: **CONFIRMED STRUCTURE**

**Verification Method**:
```bash
python -c "import numpy as np; sample = np.load('~/images/.../xxx.npz'); ..."
```

**NPZ File Contents**:
```python
{
    'motion_info': (6,),           # Metadata
    'betas': (10,),                # Body shape parameters
    'poses': (267, 165),           # All poses (267 frames, 165 params per frame)
    'global_ori': (267, 3),        # Global orientation per frame
    'trans': (267, 3),             # Global translation per frame
    'mocap_frame_rate': scalar,    # Frame rate
    'gender': scalar,              # Gender label
}
```

**Parameter Breakdown** (per frame):
- `poses[:, 0:63]` → **body_pose** (21 joints × 3)
- `poses[:, 63:108]` → **left_hand_pose** (15 joints × 3)
- `poses[:, 108:153]` → **right_hand_pose** (15 joints × 3)
- `poses[:, 153:165]` → **face poses** (jaw, eyes, etc.)
- `betas` → **body shape** (10 dims)
- `global_ori` → **global_orient** (3 dims)
- `trans` → **transl** (3 dims)

**Total SMPLX Output Dimensions**: **169**
- body_pose: 63
- betas: 10
- global_orient: 3
- transl: 3
- left_hand_pose: 45
- right_hand_pose: 45

**PKL Format** (updated):
```python
{
    'pov_img_path': 'seq_000000_frame_0002_ego.png',
    '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
    'smplx_params': {
        'betas': (10,),           # from npz['betas']
        'body_pose': (63,),       # from npz['poses'][:, 0:63]
        'global_orient': (3,),    # from npz['global_ori']
        'transl': (3,),           # from npz['trans']
        'left_hand_pose': (45,),  # from npz['poses'][:, 63:108]
        'right_hand_pose': (45,), # from npz['poses'][:, 108:153]
    },
    'mo2cap2_local_joints': (15, 3),  # For evaluation
}
```

---

### TODO #3: Pipeline Differences ✅ CLARIFIED

**Question**: How should the two streams process images differently?

**Answer**: **DIFFERENT PROCESSING STRATEGIES**

**POV Stream** (1024×1024 fisheye):
```
Input: 1024×1024 fisheye image
  ↓
CropCircle (crop fisheye circular ROI)
  ↓
FisheyeUndistortion (correct distortion)
  ↓
Resize(256, 256)
  ↓
Normalize (ImageNet mean/std)
  ↓
UndistortViT
  ↓
Output: T'_ego (B, 256, 768)
```

**3rd Stream** (1280×720 wide-angle):
```
Input: 1280×720 wide-angle image
  ↓
Resize(256, 256) - direct resize, NO undistortion
  ↓
Normalize (ImageNet mean/std)
  ↓
VisionTransformerWithTaskTokens
  ↓
Output: T'_3rd (B, 256, 768) + T'_task (B, N_task, 768)
```

**Key Points**:
1. ✅ POV uses fisheye correction, 3rd does NOT
2. ✅ Both resize to 256×256 (ensures same patch count)
3. ✅ 256×256 with patch_size=16 → 256 patches (16×16)
4. ✅ Token dimensions match → can concatenate [T'_ego, T'_3rd, T'_task]

**Pipeline Implementation**:
- `LoadDualImageFromFile`: Load both images with different resolutions
- `Generate2DPoseDual`: Generate 2D projections for both views
- `CropCircleDual`: Only apply to POV, skip for 3rd
- `ResizeImageDual`: Resize both to 256×256
- `ToTensorDual`: Convert both to tensors
- `NormalizeTensorDual`: Normalize both with ImageNet stats
- `CollectDual`: Separate into `pov_img` and `third_img`

---

### TODO #4: Model Code Structure ✅ CLARIFIED

**Question**: Do we need new model files? How to structure the code?

**Answer**: **4 NEW FILES + 1 REUSE**

**New Files to Create**:

1. **`mmpose/models/backbones/vit_with_task_tokens.py`**
   - Type: New file
   - Base: Inherit from `mmpose/models/backbones/vit.py::VisionTransformer`
   - Purpose: Standard ViT + learnable task tokens for 3rd view
   - Key additions:
     - `self.task_tokens = nn.Parameter(torch.zeros(1, N_task, embed_dim))`
     - Modified `forward()` to return `(image_tokens, task_tokens)`

2. **`mmpose/models/necks/cross_view_fusion.py`**
   - Type: New file
   - Base: PyTorch `nn.TransformerEncoder`
   - Purpose: 3-layer Transformer to fuse dual-view features
   - Input: `[T'_ego, T'_3rd, T'_task]` concatenated
   - Output: `T''_task` (fused task tokens)

3. **`mmpose/models/heads/smplx_regression_head.py`**
   - Type: New file
   - Base: Inspired by `mmpose/models/heads/topdown_heatmap_simple_head.py`
   - Purpose: MLP head to regress SMPLX parameters
   - Input: `T''_task` (B, N_task, 768)
   - Output: SMPLX params dict (169 dims total)

4. **`mmpose/models/detectors/dual_view_pose.py`**
   - Type: New file
   - Base: Inherit from `mmpose/models/detectors/base.py::BasePose`
   - Purpose: Top-level detector integrating all modules
   - Components:
     - `pov_backbone` (UndistortViT - reused)
     - `third_backbone` (VisionTransformerWithTaskTokens - new)
     - `fusion_neck` (CrossViewFusion - new)
     - `smplx_head` (SMPLXRegressionHead - new)

**Reused Files (No Modification)**:

5. **`mmpose/models/egocentric/undistort_vit.py`**
   - Type: Existing, reuse directly
   - Class: `UndistortViT`
   - Purpose: POV backbone with fisheye undistortion
   - Usage: Referenced in config as `pov_backbone`

**Registration** (Modify `__init__.py` in 4 places):
- `mmpose/models/backbones/__init__.py` → add `VisionTransformerWithTaskTokens`
- `mmpose/models/necks/__init__.py` → add `CrossViewFusion`
- `mmpose/models/heads/__init__.py` → add `SMPLXRegressionHead`
- `mmpose/models/detectors/__init__.py` → add `DualViewPose`

**Code Organization**:
```
mmpose/models/
├── backbones/
│   ├── vit.py (existing, base class)
│   └── vit_with_task_tokens.py (NEW - 3rd view backbone)
├── egocentric/
│   └── undistort_vit.py (existing, reuse for POV)
├── necks/
│   └── cross_view_fusion.py (NEW - fusion module)
├── heads/
│   └── smplx_regression_head.py (NEW - regression head)
└── detectors/
    ├── base.py (existing, base class)
    └── dual_view_pose.py (NEW - top-level detector)
```

---

## 🎯 Next Steps

All TODOs have been resolved. Ready to proceed with implementation:

### Step 1: Complete Pipeline Implementation ✅ (Already done)
- 8 dual transforms implemented in `mmpose/datasets/pipelines/ego_transform.py`

### Step 2: Implement Model Architecture (Next)
1. Create `vit_with_task_tokens.py`
2. Create `cross_view_fusion.py`
3. Create `smplx_regression_head.py`
4. Create `dual_view_pose.py`
5. Update 4 `__init__.py` files for registration

### Step 3: Create Training Config
- `configs/egofullbody/bedlam_dual_view_train.py`
- Configure dual backbones, fusion, and head

### Step 4: Testing & Training
- Unit tests for each module
- Integration test for full pipeline
- Start training on 31,291 dual-view pairs

---

## 📝 Updated Documentation

The following document has been updated with verified information:
- ✅ `docs/BEDLAM_DUAL_VIEW_IMPLEMENTATION_PLAN.md`
  - TODO #1: Updated with 1280×720 resolution
  - TODO #2: Updated with SMPLX params structure
  - TODO #3: Updated with pipeline differences
  - TODO #4: Updated with model code structure

---

**Status**: ✅ All verifications complete  
**Ready for**: Model architecture implementation  
**Estimated Time**: 2-3 days for full model implementation
