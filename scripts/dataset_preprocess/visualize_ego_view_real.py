#!/usr/bin/env python3
"""
Visualize Ego View Projection with Real Images
Verifies the calculation of Ego Camera Extrinsics and 2D Projection by overlaying on actual dataset images.
"""

import os
import sys
import torch
import numpy as np
import smplx
import glob
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import plotly.graph_objects as go
import cv2
from tqdm import tqdm

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)

from scripts.dataset_preprocess.preprocess_bedlam_dual_with_bbox_with_dual_2D import (
    get_head_rotation_matrix,
    compute_ego_camera_extrinsics,
    project_pinhole_ego
)

def load_smplx_model(model_path, gender):
    return smplx.create(model_path, model_type='smplx', gender=gender, use_pca=False, batch_size=1)

def parse_filename(filename):
    """
    解析文件名，提取序列号和帧号
    格式: seq_XXXXXX_frame_YYYY_ego.png
    """
    try:
        parts = filename.replace('.png', '').split('_')
        if len(parts) >= 4 and parts[0] == 'seq' and parts[2] == 'frame':
            seq_num = parts[1]
            frame_num = parts[3]
            return (seq_num, frame_num)
    except:
        pass
    return None

def visualize_2d_projection(joints_2d, img_path, output_path):
    # Load image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to load image: {img_path}")
        return
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_h, img_w = img.shape[:2]
    
    plt.figure(figsize=(10, 10))
    plt.imshow(img)
    
    valid = (joints_2d[:, 0] != -1)
    plt.scatter(joints_2d[valid, 0], joints_2d[valid, 1], s=10, c='blue')
    
    # Annotate some key joints
    key_joints = {
        0: 'Pelvis',
        15: 'Head',
        20: 'L_Wrist',
        21: 'R_Wrist',
        10: 'L_Foot',
        11: 'R_Foot'
    }
    
    for idx, name in key_joints.items():
        if valid[idx]:
            plt.text(joints_2d[idx, 0], joints_2d[idx, 1], name, fontsize=8, color='yellow')
            
    plt.title(f"Ego View Projection (2D)\n{os.path.basename(img_path)}")
    plt.axis('off')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved 2D visualization to {output_path}")

def main():
    # Paths from run_bedlam_dual_preprocess_2D.sh
    pov_img_dir = '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego'
    smplx_dir = '/home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz'
    smplx_model_dir = '/home/boyang_intern/VR_fullbody/human_models'
    output_dir = 'output/ego_vis_test_real'
    os.makedirs(output_dir, exist_ok=True)
    
    # Scan images
    print(f"Scanning images in {pov_img_dir}...")
    pov_images = sorted(glob.glob(os.path.join(pov_img_dir, '*.png')))
    if not pov_images:
        print("No images found.")
        return
        
    # Select 5 random samples
    np.random.seed(42)
    selected_images = np.random.choice(pov_images, 5, replace=False)
    
    # Load models
    print("Loading SMPLX models...")
    smplx_models = {
        'male': load_smplx_model(smplx_model_dir, 'male'),
        'female': load_smplx_model(smplx_model_dir, 'female')
    }
    
    for img_path in selected_images:
        filename = os.path.basename(img_path)
        parsed = parse_filename(filename)
        if not parsed:
            print(f"Failed to parse filename: {filename}")
            continue
            
        seq_num, frame_num = parsed
        frame_idx = int(frame_num)
        
        # Load NPZ
        npz_path = os.path.join(smplx_dir, f"seq_{seq_num}.npz")
        if not os.path.exists(npz_path):
            print(f"NPZ not found for seq {seq_num} at {npz_path}")
            continue
        
        print(f"Processing {filename} -> {npz_path}")
        
        try:
            data = np.load(npz_path, allow_pickle=True)
            
            if 'poses' in data:
                poses = data['poses']
                betas = data['betas']
                gender = str(data['gender'])
                
                if frame_idx >= len(poses):
                    print(f"Frame index {frame_idx} out of bounds (len {len(poses)})")
                    continue
                
                pose = poses[frame_idx]
                beta = betas
                if len(beta.shape) == 2:
                    beta = beta[0]
                
                # Prepare params
                global_orient = np.zeros((1, 3), dtype=np.float32)
                transl = np.zeros((1, 3), dtype=np.float32)
                body_pose = pose[3:66]
                
                torch_params = {
                    'betas': torch.tensor(beta, dtype=torch.float32).unsqueeze(0),
                    'global_orient': torch.tensor(global_orient, dtype=torch.float32),
                    'body_pose': torch.tensor(body_pose, dtype=torch.float32).unsqueeze(0),
                    'transl': torch.tensor(transl, dtype=torch.float32),
                    'left_hand_pose': torch.tensor(pose[75:120], dtype=torch.float32).unsqueeze(0),
                    'right_hand_pose': torch.tensor(pose[120:165], dtype=torch.float32).unsqueeze(0),
                    'jaw_pose': torch.tensor(pose[66:69], dtype=torch.float32).unsqueeze(0),
                    'leye_pose': torch.tensor(pose[69:72], dtype=torch.float32).unsqueeze(0),
                    'reye_pose': torch.tensor(pose[72:75], dtype=torch.float32).unsqueeze(0),
                }
                
                # Model
                model = smplx_models[gender]
                
                # Forward
                with torch.no_grad():
                    output = model(**torch_params)
                    joints = output.joints[0].numpy() # (127, 3)
                
                # Get Head Rotation
                R_head = get_head_rotation_matrix(body_pose, global_orient=global_orient[0])
                
                # Get Head Position (Index 15)
                head_pos = joints[15]
                
                # Compute Extrinsics
                R_w2c, T_w2c = compute_ego_camera_extrinsics(head_pos.reshape(1, 3), R_head.reshape(1, 3, 3))
                R = R_w2c[0]
                T = T_w2c[0]
                
                # Transform Joints
                joints_cam = np.dot(joints, R.T) + T
                
                # Project
                img = cv2.imread(img_path)
                img_h, img_w = img.shape[:2]
                
                # Use 90 deg HFOV for now as a baseline
                joints_2d = project_pinhole_ego(joints_cam, hfov_deg=90, img_w=img_w, img_h=img_h)
                
                # Visualize
                visualize_2d_projection(joints_2d, img_path, os.path.join(output_dir, f"{seq_num}_{frame_num}_2d.png"))
                
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == '__main__':
    main()
