# BEDLAM 3rd-Person Image Reorganization

**Date**: 2025-10-17  
**Task**: Reorganize 3rd-person view images to match POV structure  
**Status**: ✅ Complete

---

## 📋 Overview

To support dual-view (POV + 3rd-person) training, we reorganized the BEDLAM 3rd-person images from a nested folder structure to a flat structure matching the POV images.

---

## 🔄 Structure Transformation

### Original Structure (3rd-person)

```
~/images/gendered_0_499/image_part1_0_499_3rd/
├── seq_000000/
│   ├── seq_000000_0002.png
│   ├── seq_000000_0005.png
│   └── ...
├── seq_000001/
│   ├── seq_000001_0002.png
│   └── ...
└── ... (500 sequence folders)
```

**Issues:**
- ❌ Nested structure (500 folders)
- ❌ Inconsistent naming: `seq_000000_0002.png` (missing "frame_" prefix)
- ❌ No view indicator suffix
- ❌ Difficult to pair with POV images

### New Structure (3rd-person)

```
~/images/gendered_0_499/image_part1_0_499_3rd_flat/
├── seq_000000_frame_0002_3rd.png
├── seq_000000_frame_0005_3rd.png
├── seq_000001_frame_0002_3rd.png
└── ... (31,291 images at root level)
```

**Improvements:**
- ✅ Flat structure (all images in one folder)
- ✅ Consistent naming with POV: `seq_XXXXXX_frame_YYYY_3rd.png`
- ✅ Clear view indicator: `_3rd` suffix
- ✅ Easy to pair: just replace `_ego` with `_3rd`

### POV Structure (Reference)

```
~/images/gendered_0_499/image_part1_0_499_pov/
├── seq_000000_frame_0002_ego.png
├── seq_000000_frame_0005_ego.png
├── seq_000001_frame_0002_ego.png
└── ... (31,291 images at root level)
```

---

## 🛠️ Implementation

### Script 1: Reorganization

**File**: `scripts/dataset_preprocess/reorganize_3rd_images.py`

**Function**:
1. Traverse all 500 sequence folders
2. Extract sequence and frame numbers from filenames
3. Rename and copy to flat structure with consistent naming
4. Add `_3rd` suffix for view identification

**Execution**:
```bash
cd /home/boyang_intern/VR_fullbody
python scripts/dataset_preprocess/reorganize_3rd_images.py
```

**Output**:
```
📂 Source directory: ~/images/gendered_0_499/image_part1_0_499_3rd
📂 Target directory: ~/images/gendered_0_499/image_part1_0_499_3rd_flat
✅ Created target directory
📊 Found 500 sequence folders
Processing sequences: 100%
✅ Reorganization complete!
   Total images found: 31291
   Images processed: 31291
   Images in target directory: 31291
```

### Script 2: Verification

**File**: `scripts/dataset_preprocess/verify_pov_3rd_correspondence.py`

**Function**:
1. Parse all POV and 3rd-person filenames
2. Extract (sequence, frame) tuples
3. Check for 1-to-1 correspondence
4. Report statistics and mismatches

**Execution**:
```bash
cd /home/boyang_intern/VR_fullbody
python scripts/dataset_preprocess/verify_pov_3rd_correspondence.py
```

**Output**:
```
BEDLAM POV & 3rd-Person Image Correspondence Verification
📊 POV images: 31291
📊 3rd images: 31291

CORRESPONDENCE ANALYSIS
✅ Images in both POV and 3rd: 31291
⚠️  Images only in POV: 0
⚠️  Images only in 3rd: 0

SUMMARY
✅ PERFECT MATCH! All POV images have corresponding 3rd images.
   Total matched pairs: 31291
```

---

## 📊 Statistics

| Metric | Value |
|--------|-------|
| **Total Sequences** | 500 |
| **Total Image Pairs** | 31,291 |
| **POV Images** | 31,291 |
| **3rd-Person Images** | 31,291 |
| **Matched Pairs** | 31,291 (100%) |
| **Missing/Extra Images** | 0 |
| **Disk Space (3rd flat)** | ~16 GB |

---

## 🎯 Usage for Dual-View Training

### Option 1: Load Both Images in Dataset

```python
class DualViewBedlamDataset(Dataset):
    def prepare_data(self, idx):
        data = self.data_info[idx]
        
        # POV image
        pov_path = os.path.join(self.pov_img_prefix, data['img_path'])
        
        # 3rd-person image (replace '_ego' with '_3rd')
        third_img_name = data['img_path'].replace('_ego.png', '_3rd.png')
        third_path = os.path.join(self.third_img_prefix, third_img_name)
        
        result = {
            'pov_image_file': pov_path,
            'third_image_file': third_path,
            'keypoints_3d': data['mo2cap2_local_joints'],
            # ...
        }
        return result
```

### Option 2: Flexible Image Pairing

```python
# Get corresponding image paths
def get_image_pair(seq_num, frame_num):
    """Get POV and 3rd-person image paths for a given sequence and frame."""
    pov_path = f"~/images/gendered_0_499/image_part1_0_499_pov/seq_{seq_num:06d}_frame_{frame_num:04d}_ego.png"
    third_path = f"~/images/gendered_0_499/image_part1_0_499_3rd_flat/seq_{seq_num:06d}_frame_{frame_num:04d}_3rd.png"
    return pov_path, third_path

# Example usage
pov, third = get_image_pair(0, 2)
# pov:   ~/images/.../seq_000000_frame_0002_ego.png
# third: ~/images/.../seq_000000_frame_0002_3rd.png
```

---

## 📁 File Paths Summary

| Description | Path |
|-------------|------|
| **POV Images** | `~/images/gendered_0_499/image_part1_0_499_pov/` |
| **3rd Images (Original)** | `~/images/gendered_0_499/image_part1_0_499_3rd/` |
| **3rd Images (Flat)** | `~/images/gendered_0_499/image_part1_0_499_3rd_flat/` |
| **Reorganization Script** | `scripts/dataset_preprocess/reorganize_3rd_images.py` |
| **Verification Script** | `scripts/dataset_preprocess/verify_pov_3rd_correspondence.py` |

---

## 🔧 Naming Convention

### POV Image
```
seq_000000_frame_0002_ego.png
│   │      │     │      └─ View indicator: ego (POV)
│   │      │     └──────── Frame number: 0002
│   │      └────────────── Separator: "frame_"
│   └───────────────────── Sequence number: 000000
└───────────────────────── Prefix: "seq_"
```

### 3rd-Person Image
```
seq_000000_frame_0002_3rd.png
│   │      │     │      └─ View indicator: 3rd (third-person)
│   │      │     └──────── Frame number: 0002
│   │      └────────────── Separator: "frame_"
│   └───────────────────── Sequence number: 000000
└───────────────────────── Prefix: "seq_"
```

**Pairing Rule**: Replace `_ego` with `_3rd` in the filename.

---

## ✅ Next Steps

1. **Modify Dataset Class**: Update `MyBedlamEgoDataset` to support dual-view loading
2. **Update Pipeline**: Modify data transforms to handle two images
3. **Adjust Model Input**: Modify model architecture to accept dual-view inputs
4. **Update Preprocessing**: Ensure both views use same camera parameters and transformations

---

## 🎓 Key Insights

1. **1-to-1 Correspondence**: Every POV image has exactly one matching 3rd-person image
2. **Synchronized Captures**: Both views are captured simultaneously (same sequence and frame)
3. **Consistent Structure**: Flat structure makes pairing trivial (just change suffix)
4. **Same Annotations**: Both views share the same ground truth 3D pose (from SMPLX)

---

**Last Updated**: 2025-10-17  
**Author**: boyang_intern  
**Related Documents**: 
- `BEDLAM_EGO_DATASET_ADDED_AND_TRAINED_RECORD.md`
- `BEDLAM_TRAINING_RECORD.md`
