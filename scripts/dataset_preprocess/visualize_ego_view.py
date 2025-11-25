#!/usr/bin/env python3
"""
Visualize Ego View Projection
Verifies the calculation of Ego Camera Extrinsics and 2D Projection.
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

def visualize_3d_camera_frame(joints_cam, output_path):
    """Visualize joints in Camera Frame (Z forward, Y down, X right)"""
    
    # Invert Y and Z for visualization in standard Plotly (Z up)
    # We want to see it as the camera sees it.
    # Camera Frame: X Right, Y Down, Z Forward.
    # Plotly: X Right, Y Up, Z Forward (usually).
    # So we flip Y.
    
    vis_joints = joints_cam.copy()
    vis_joints[:, 1] = -vis_joints[:, 1] # Flip Y for visualization
    
    fig = go.Figure(data=[go.Scatter3d(
        x=vis_joints[:, 0],
        y=vis_joints[:, 1],
        z=vis_joints[:, 2],
        mode='markers',
        marker=dict(size=4, color=vis_joints[:, 2], colorscale='Viridis'),
        text=[str(i) for i in range(len(vis_joints))]
    )])
    
    # Add camera at origin
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0],
        mode='markers',
        marker=dict(size=10, color='red'),
        name='Camera'
    ))
    
    fig.update_layout(
        scene=dict(
            xaxis_title='X (Right)',
            yaxis_title='-Y (Up)',
            zaxis_title='Z (Forward)',
            aspectmode='data'
        ),
        title='Joints in Camera Frame'
    )
    
    fig.write_html(output_path)
    print(f"Saved 3D visualization to {output_path}")

def visualize_2d_projection(joints_2d, img_w, img_h, output_path):
    plt.figure(figsize=(10, 10))
    plt.xlim(0, img_w)
    plt.ylim(img_h, 0) # Invert Y for image coords
    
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
            plt.text(joints_2d[idx, 0], joints_2d[idx, 1], name, fontsize=8)
            
    plt.title("Ego View Projection (2D)")
    plt.grid(True)
    plt.savefig(output_path)
    print(f"Saved 2D visualization to {output_path}")

def main():
    data_root = '/home/boyang_intern/images/gendered_ground_truth' # Or wherever NPZ files are
    smplx_model_dir = '/home/boyang_intern/VR_fullbody/human_models'
    output_dir = 'output/ego_vis_test'
    os.makedirs(output_dir, exist_ok=True)
    
    # Find a file
    npz_files = glob.glob(os.path.join(data_root, '**', '*.npz'), recursive=True)
    if not npz_files:
        print("No NPZ files found.")
        return
        
    npz_path = npz_files[0] # Pick first one
    print(f"Processing {npz_path}")
    
    data = np.load(npz_path)
    gender = 'male' if 'male' in npz_path else 'female'
    
    # Load Model
    model = load_smplx_model(smplx_model_dir, gender)
    
    # Get a frame
    frame_idx = 0
    poses = data['poses'][frame_idx]
    betas = data['betas'][:10]
    
    # Set Global Orient and Transl to 0 as requested
    global_orient = np.zeros((1, 3), dtype=np.float32)
    transl = np.zeros((1, 3), dtype=np.float32)
    
    body_pose = poses[3:66]
    # Keep body pose!
    
    # Prepare torch params
    torch_params = {
        'betas': torch.tensor(betas, dtype=torch.float32).unsqueeze(0),
        'global_orient': torch.tensor(global_orient, dtype=torch.float32),
        'body_pose': torch.tensor(body_pose, dtype=torch.float32).unsqueeze(0),
        'transl': torch.tensor(transl, dtype=torch.float32),
        # Add other params if needed (hands, etc) to avoid errors, but body_pose is main
        'left_hand_pose': torch.tensor(poses[75:120], dtype=torch.float32).unsqueeze(0),
        'right_hand_pose': torch.tensor(poses[120:165], dtype=torch.float32).unsqueeze(0),
        'jaw_pose': torch.tensor(poses[66:69], dtype=torch.float32).unsqueeze(0),
        'leye_pose': torch.tensor(poses[69:72], dtype=torch.float32).unsqueeze(0),
        'reye_pose': torch.tensor(poses[72:75], dtype=torch.float32).unsqueeze(0),
    }
    
    # Forward
    with torch.no_grad():
        output = model(**torch_params)
        joints = output.joints[0].numpy() # (127, 3)
        
    # Get Head Rotation
    # Note: get_head_rotation_matrix expects numpy
    R_head = get_head_rotation_matrix(body_pose, global_orient=global_orient[0])
    
    # Get Head Position (Index 15)
    head_pos = joints[15]
    
    # Compute Extrinsics
    # Function expects (N, 3) and (N, 3, 3)
    R_w2c, T_w2c = compute_ego_camera_extrinsics(head_pos.reshape(1, 3), R_head.reshape(1, 3, 3))
    
    # Use first element
    R = R_w2c[0] # (3, 3)
    T = T_w2c[0] # (3,)
    
    # Transform Joints to Camera Frame
    # P_cam = R @ P_world + T (if P is column)
    # P_cam^T = P_world @ R^T + T^T
    
    joints_cam = np.dot(joints, R.T) + T
    
    # Project
    joints_2d = project_pinhole_ego(joints_cam, hfov_deg=90, img_w=1024, img_h=1024)
    
    # Visualize
    visualize_3d_camera_frame(joints_cam, os.path.join(output_dir, 'ego_3d.html'))
    visualize_2d_projection(joints_2d, 1024, 1024, os.path.join(output_dir, 'ego_2d.png'))

if __name__ == '__main__':
    main()
