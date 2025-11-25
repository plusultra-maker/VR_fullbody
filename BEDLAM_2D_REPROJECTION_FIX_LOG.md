# BEDLAM 2D Reprojection Fix Log

## Issue
The initial implementation of 2D joint reprojection for the 3rd-person view resulted in "invisible" joints ([-1, -1]).
Debug traces showed that the projected 2D coordinates were far outside the image boundaries (e.g., X > 4000).

## Diagnosis
The coordinate transformation from Unreal Engine World Space to OpenCV Camera Space was incorrect.

**Incorrect Mapping (Previous):**
- Camera X (Right) = Unreal X (Forward)  <-- WRONG
- Camera Y (Down) = -Unreal Z (Up)       <-- CORRECT
- Camera Z (Forward) = Unreal Y (Right)  <-- WRONG

This mapping assumed the camera was looking down the Unreal Y-axis, but in BEDLAM (and standard Unreal setup), the camera looks down the Unreal X-axis.

## Fix
Updated `world_to_camera_coords_3rd` in `scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_2D.py`.

**Correct Mapping (New):**
- Camera X (Right) = Unreal Y (Right)
- Camera Y (Down) = -Unreal Z (Up)
- Camera Z (Forward) = Unreal X (Forward)

## Verification
Debug traces on Frame 0 confirmed the fix:
- **Pelvis World Pos:** `[3.71, 1.01, 1.03]` (X, Y, Z)
- **Camera Pos:** `[1.01, 0.67, 3.71]` (X, Y, Z) -> Depth is 3.71m (Correct)
- **2D Pixel:** `(911.0, 538.7)` -> Inside image (1280x720)

## Status
- Code fixed.
- Debug instrumentation removed.
- Frame limit removed.
- Ready for full dataset processing.
