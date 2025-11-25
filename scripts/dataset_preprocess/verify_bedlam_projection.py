#!/usr/bin/env python3
"""
BEDLAM 2D Projection Verification Script
Randomly selects 5 sequences and 3 frames per sequence to visualize 2D joint projection.
"""

import os
import sys
import cv2
import numpy as np
import random
import glob
from pathlib import Path
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

# Import functions from the main preprocessing script
from scripts.dataset_preprocess.preprocess_bedlam_dual_with_bbox_with_2D import (
    parse_csv_render_params,
    load_smplx_model,
    smplx_forward,
    compute_2d_joints_3rd_view,
    parse_filename
)

def main():
    # Configuration
    pov_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_ego"
    third_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd"
    smplx_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz"
    smplx_model_dir = "/home/boyang_intern/VR_fullbody/human_models"
    csv_path = "/home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv"
    output_dir = "/home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_verification_random"
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving visualizations to: {output_dir}")

    # 1. Load Render Params
    print("Loading render params...")
    render_params = parse_csv_render_params(csv_path)
    
    # 2. Scan Images and Group by Sequence
    print("Scanning images...")
    third_images = glob.glob(os.path.join(third_img_dir, "*.png"))
    seq_map = {} # seq_name -> list of filenames
    
    for img_path in third_images:
        filename = os.path.basename(img_path)
        # Filename format: seq_XXXXXX_frame_XXXX_3rd.png
        parts = filename.split('_')
        if len(parts) >= 2:
            seq_name = f"{parts[0]}_{parts[1]}" # seq_000000
            if seq_name not in seq_map:
                seq_map[seq_name] = []
            seq_map[seq_name].append(filename)
            
    # 3. Random Selection
    all_seqs = list(seq_map.keys())
    selected_seqs = random.sample(all_seqs, 5)
    
    print(f"Selected sequences: {selected_seqs}")
    
    # 4. Load SMPLX Model
    print("Loading SMPLX models...")
    device = 'cuda'
    male_model = load_smplx_model(smplx_model_dir, 'male', device=device)
    female_model = load_smplx_model(smplx_model_dir, 'female', device=device)
    
    # 5. Process and Visualize
    for seq_name in selected_seqs:
        print(f"\nProcessing sequence: {seq_name}")
        
        # Get render params for this sequence
        if seq_name not in render_params:
            print(f"  ⚠️ Warning: No render params for {seq_name}, skipping.")
            continue
            
        seq_params = render_params[seq_name]
        init_position = seq_params['init_position']
        init_yaw = seq_params['yaw']
        camera_hfov = seq_params['camera_hfov']
        
        # Select 3 random frames
        frames = seq_map[seq_name]
        if len(frames) > 3:
            selected_frames = random.sample(frames, 3)
        else:
            selected_frames = frames
            
        # Load SMPLX data for the sequence
        npz_path = os.path.join(smplx_dir, f"{seq_name}.npz")
        if not os.path.exists(npz_path):
            print(f"  ⚠️ Warning: NPZ not found: {npz_path}")
            continue
            
        try:
            npz_data = np.load(npz_path)
            # Need to map frame filename to index in NPZ
            # NPZ usually stores data as arrays where index corresponds to frame number
            # But we need to be careful about frame indices.
            # Filename: seq_000000_frame_0002_3rd.png -> frame_idx = 2
        except Exception as e:
            print(f"  ❌ Error loading NPZ: {e}")
            continue

        for img_filename in selected_frames:
            # Parse frame index
            try:
                parts = img_filename.split('_')
                # seq_000000_frame_0002_3rd.png
                # parts: ['seq', '000000', 'frame', '0002', '3rd.png']
                frame_idx = int(parts[3])
            except:
                print(f"  ❌ Could not parse frame index from {img_filename}")
                continue
                
            print(f"  - Frame {frame_idx} ({img_filename})")
            
            # Extract SMPLX params for this frame
            # Check if frame_idx is within bounds
            num_frames = len(npz_data['poses'])
            if frame_idx >= num_frames:
                print(f"    ⚠️ Frame index {frame_idx} out of bounds (max {num_frames})")
                continue

            # Prepare params
            gender = str(npz_data['gender'])
            smplx_model = female_model if gender == 'female' else male_model
            
            # Extract parameters for specific frame
            params = {}
            params['betas'] = npz_data['betas'][frame_idx] if len(npz_data['betas'].shape) > 1 else npz_data['betas']
            params['body_pose'] = npz_data['poses'][frame_idx, 3:66]
            params['global_orient'] = npz_data['poses'][frame_idx, :3]
            params['transl'] = npz_data['trans'][frame_idx]
            
            # Forward pass
            try:
                joints_3d = smplx_forward(smplx_model, params, device=device)
                joints_3d_global = joints_3d[:55] # First 55 joints
                
                # Compute 2D joints
                joints_2d = compute_2d_joints_3rd_view(
                    joints_smplx=joints_3d_global,
                    init_position=init_position,
                    init_yaw=init_yaw,
                    camera_hfov=camera_hfov
                )
                
                # Visualize
                img_path = os.path.join(third_img_dir, img_filename)
                img = cv2.imread(img_path)
                if img is None:
                    print("    ❌ Failed to read image")
                    continue
                    
                # Draw joints
                visible_count = 0
                for jx, jy in joints_2d:
                    if jx >= 0 and jy >= 0:
                        cv2.circle(img, (int(jx), int(jy)), 4, (0, 0, 255), -1)
                        visible_count += 1
                
                # Add text info
                cv2.putText(img, f"Seq: {seq_name} Frame: {frame_idx}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(img, f"Vis: {visible_count}/55", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                save_path = os.path.join(output_dir, f"vis_{seq_name}_f{frame_idx:04d}.jpg")
                cv2.imwrite(save_path, img)
                print(f"    ✅ Saved to {save_path}")
                
            except Exception as e:
                print(f"    ❌ Error processing frame: {e}")
                import traceback
                traceback.print_exc()

if __name__ == "__main__":
    main()
