# 6D Rotation Decoding Fix Summary

## Issue Description
The evaluation metrics (MPJPE) were excellent, but the visualized motion (NPZ files) appeared incorrect. This discrepancy suggested that while the model was learning the correct 6D representation (minimizing loss), the conversion back to rotation matrices/axis-angles for visualization was flawed.

## Diagnosis
1. **Preprocessing Logic** (`scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D.py`):
   - The 6D rotation is created by concatenating the first two columns of the rotation matrix.
   - Code: `np.concatenate([rot_mat[:, 0], rot_mat[:, 1]], axis=0)`
   - Resulting Layout: `[r11, r21, r31, r12, r22, r32]` (Planar / Column-major-ish blocks).

2. **Decoding Logic** (`mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`):
   - The old code used `x.reshape(-1, 3, 2)`.
   - This assumes the input layout is `[r11, r12, r21, r22, r31, r32]` (Interleaved).
   - **Mismatch**: The decoder was mixing elements from column 1 and column 2, resulting in scrambled rotation matrices.

## Fix Implementation
Updated `rot6d_to_rotmat_numpy` in `mmpose/datasets/datasets/egocentric/bedlam_dual_view_dataset.py`:

```python
def rot6d_to_rotmat_numpy(x):
    # x shape: (N, 6)
    # Preprocessing uses np.concatenate([col1, col2]), so x is [c1, c2]
    a1 = x[:, :3] # First column
    a2 = x[:, 3:6] # Second column
    
    # Normalize a1
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    
    # Project a2 to be orthogonal to b1
    b2 = a2 - np.sum(b1 * a2, axis=1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=1, keepdims=True)
    
    # Cross product for third column
    b3 = np.cross(b1, b2)
    
    # Stack columns
    rot_mats = np.stack((b1, b2, b3), axis=-1)
    return rot_mats
```

## Verification
1. **Execution**: Ran `test.sh` to generate new predictions.
2. **Metrics**: Body MPJPE remains low (~0.0485 mm), confirming the model weights are valid.
3. **Inspection**: Checked the generated NPZ file (`seq_001972.npz`).
   - `poses` values are now valid axis-angle vectors (magnitude < Pi).
   - Structure matches SMPL-X requirements.

## Conclusion
The visualization pipeline now correctly inverts the preprocessing logic. The generated NPZ files should now visually match the ground truth.
