#!/usr/bin/env python3
"""
BEDLAM Frame Alignment Verification Script
Checks for frame misalignment by projecting GT from adjacent frames onto a target frame image.
"""

import os
import sys
import cv2
import numpy as np
import random
import glob
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import functions from the main preprocessing script
from scripts.dataset_preprocess.preprocess_bedlam_dual_with_bbox_with_2D import (
    parse_csv_render_params,
    load_smplx_model,
    smplx_forward,
    compute_2d_joints_3rd_view
)

def main():
    # Configuration
    pov_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_ego"
    third_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd"
    smplx_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz"
    smplx_model_dir = "/home/boyang_intern/VR_fullbody/human_models"
    csv_path = "/home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv"
    output_dir = "/home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_alignment_check"
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving visualizations to: {output_dir}")

    # 1. Load Render Params
    print("Loading render params...")
    render_params = parse_csv_render_params(csv_path)
    
    # 2. Scan available sequences
    print("Scanning sequences...")
    npz_files = glob.glob(os.path.join(smplx_dir, "*.npz"))
    all_seqs = [os.path.splitext(os.path.basename(f))[0] for f in npz_files]
    
    # 3. Select Sequences
    fixed_seqs = ['seq_001452', 'seq_003820']
    # Filter out fixed seqs from pool to avoid duplicates
    pool_seqs = [s for s in all_seqs if s not in fixed_seqs]
    if len(pool_seqs) >= 3:
        random_seqs = random.sample(pool_seqs, 3)
    else:
        random_seqs = pool_seqs
        
    selected_seqs = fixed_seqs + random_seqs
    print(f"Selected sequences: {selected_seqs}")
    
    # 4. Load SMPLX Model
    print("Loading SMPLX models...")
    device = 'cuda'
    male_model = load_smplx_model(smplx_model_dir, 'male', device=device)
    female_model = load_smplx_model(smplx_model_dir, 'female', device=device)
    
    # 5. Process
    target_frames = [0, 50, 100]
    offsets = range(-3, 4) # -3, -2, -1, 0, 1, 2, 3
    
    for seq_name in selected_seqs:
        print(f"\nProcessing sequence: {seq_name}")
        
        if seq_name not in render_params:
            print(f"  ⚠️ Warning: No render params for {seq_name}, skipping.")
            continue
            
        seq_params = render_params[seq_name]
        init_position = seq_params['init_position']
        init_yaw = seq_params['yaw']
        camera_hfov = seq_params['camera_hfov']
        
        # Load NPZ
        npz_path = os.path.join(smplx_dir, f"{seq_name}.npz")
        if not os.path.exists(npz_path):
            print(f"  ⚠️ Warning: NPZ not found: {npz_path}")
            continue
            
        try:
            npz_data = np.load(npz_path)
            num_frames = len(npz_data['poses'])
            gender = str(npz_data['gender'])
            smplx_model = female_model if gender == 'female' else male_model
        except Exception as e:
            print(f"  ❌ Error loading NPZ: {e}")
            continue

        for img_idx in target_frames:
            # Check if image frame exists
            if img_idx >= num_frames:
                print(f"  ⚠️ Image frame {img_idx} out of bounds (max {num_frames})")
                continue
                
            img_filename = f"{seq_name}_frame_{img_idx:04d}_3rd.png"
            img_path = os.path.join(third_img_dir, img_filename)
            
            if not os.path.exists(img_path):
                print(f"  ⚠️ Image not found: {img_path}")
                continue
                
            print(f"  - Analyzing Image Frame {img_idx}")
            
            # Read image once
            base_img = cv2.imread(img_path)
            if base_img is None:
                print("    ❌ Failed to read image")
                continue

            # Generate visualizations for offsets
            for offset in offsets:
                gt_idx = img_idx + offset
                
                if gt_idx < 0 or gt_idx >= num_frames:
                    continue
                
                # Extract params for GT frame
                params = {}
                params['betas'] = npz_data['betas'][gt_idx] if len(npz_data['betas'].shape) > 1 else npz_data['betas']
                params['body_pose'] = npz_data['poses'][gt_idx, 3:66]
                params['global_orient'] = npz_data['poses'][gt_idx, :3]
                params['transl'] = npz_data['trans'][gt_idx]
                
                try:
                    # Forward pass
                    joints_3d = smplx_forward(smplx_model, params, device=device)
                    joints_3d_global = joints_3d[:55]
                    
                    # Projection
                    joints_2d = compute_2d_joints_3rd_view(
                        joints_smplx=joints_3d_global,
                        init_position=init_position,
                        init_yaw=init_yaw,
                        camera_hfov=camera_hfov
                    )
                    
                    # Draw on copy
                    vis_img = base_img.copy()
                    
                    # Color coding: 
                    # Green = Offset 0 (Current)
                    # Red = Negative Offset (Past GT on Current Image)
                    # Blue = Positive Offset (Future GT on Current Image)
                    if offset == 0:
                        color = (0, 255, 0) # Green
                    elif offset < 0:
                        color = (0, 0, 255) # Red
                    else:
                        color = (255, 0, 0) # Blue
                        
                    for jx, jy in joints_2d:
                        if jx >= 0 and jy >= 0:
                            cv2.circle(vis_img, (int(jx), int(jy)), 4, color, -1)
                    
                    # Info text
                    cv2.putText(vis_img, f"Seq: {seq_name}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(vis_img, f"Image Frame: {img_idx}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(vis_img, f"GT Frame: {gt_idx} (Offset {offset:+d})", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    save_filename = f"vis_{seq_name}_img{img_idx:04d}_gt{gt_idx:04d}_offset{offset:+d}.jpg"
                    cv2.imwrite(os.path.join(output_dir, save_filename), vis_img)
                    
                except Exception as e:
                    print(f"    ❌ Error processing GT frame {gt_idx}: {e}")

if __name__ == "__main__":
    main()
