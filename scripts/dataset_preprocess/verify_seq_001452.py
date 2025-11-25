#!/usr/bin/env python3
"""
BEDLAM 2D Projection Verification Script for seq_001452
"""

import os
import sys
import cv2
import numpy as np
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
    seq_name = "seq_001452"
    suffix = sys.argv[1] if len(sys.argv) > 1 else "before"
    
    pov_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_ego"
    third_img_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd"
    smplx_dir = "/home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz"
    smplx_model_dir = "/home/boyang_intern/VR_fullbody/human_models"
    csv_path = "/home/boyang_intern/images/highbmi_5000/be_seq_highbmi.csv"
    output_dir = f"/home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_debug_{seq_name}_{suffix}"
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"Processing {seq_name} -> {output_dir}")

    # 1. Load Render Params
    render_params = parse_csv_render_params(csv_path)
    if seq_name not in render_params:
        print(f"Error: {seq_name} not in CSV")
        return
        
    seq_params = render_params[seq_name]
    init_position = seq_params['init_position']
    init_yaw = seq_params['yaw']
    camera_hfov = seq_params['camera_hfov']
    
    print(f"Params: Pos={init_position}, Yaw={init_yaw}, HFOV={camera_hfov}")

    # 2. Load SMPLX Model
    device = 'cuda'
    male_model = load_smplx_model(smplx_model_dir, 'male', device=device)
    female_model = load_smplx_model(smplx_model_dir, 'female', device=device)
    
    # 3. Load NPZ
    npz_path = os.path.join(smplx_dir, f"{seq_name}.npz")
    npz_data = np.load(npz_path)
    gender = str(npz_data['gender'])
    smplx_model = female_model if gender == 'female' else male_model
    
    # 4. Process all frames
    img_pattern = os.path.join(third_img_dir, f"{seq_name}_frame_*_3rd.png")
    img_paths = sorted(glob.glob(img_pattern))
    
    # Limit to every 10th frame to save time, but cover the whole sequence
    for i, img_path in enumerate(img_paths):
        if i % 10 != 0: continue
        
        filename = os.path.basename(img_path)
        # seq_001452_frame_0000_3rd.png
        try:
            frame_idx = int(filename.split('_')[3])
        except:
            continue
            
        # Extract params
        params = {}
        params['betas'] = npz_data['betas'][frame_idx] if len(npz_data['betas'].shape) > 1 else npz_data['betas']
        params['body_pose'] = npz_data['poses'][frame_idx, 3:66]
        params['global_orient'] = npz_data['poses'][frame_idx, :3]
        params['transl'] = npz_data['trans'][frame_idx]
        
        # Forward
        joints_3d = smplx_forward(smplx_model, params, device=device)
        joints_3d_global = joints_3d[:55]
        
        # Projection
        joints_2d = compute_2d_joints_3rd_view(
            joints_smplx=joints_3d_global,
            init_position=init_position,
            init_yaw=init_yaw,
            camera_hfov=camera_hfov
        )
        
        # Visualize
        img = cv2.imread(img_path)
        for jx, jy in joints_2d:
            if jx >= 0 and jy >= 0:
                cv2.circle(img, (int(jx), int(jy)), 4, (0, 0, 255), -1)
        
        cv2.putText(img, f"{seq_name} f{frame_idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imwrite(os.path.join(output_dir, filename), img)
        print(f"Saved {filename}")

if __name__ == "__main__":
    main()
