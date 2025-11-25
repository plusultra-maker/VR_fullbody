#!/usr/bin/env python3
"""
Debug Ego View Orientation
Visualizes the Head Coordinate System and Camera Extrinsics in the World Frame.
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

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, project_root)

from scripts.dataset_preprocess.preprocess_bedlam_dual_with_bbox_with_dual_2D import (
    get_head_rotation_matrix,
    compute_ego_camera_extrinsics,
    project_pinhole_ego,
    project_fisheye_ego
)

def load_smplx_model(model_path, gender):
    return smplx.create(model_path, model_type='smplx', gender=gender, use_pca=False, batch_size=1)

def add_axis_trace(fig, origin, rotation_matrix, scale=0.1, name_prefix=''):
    """
    Add RGB axes to the plot at a specific origin with a specific rotation.
    """
    axes = rotation_matrix * scale
    colors = ['red', 'green', 'blue']
    names = ['X', 'Y', 'Z']
    
    for i in range(3):
        end_point = origin + axes[:, i]
        fig.add_trace(go.Scatter3d(
            x=[origin[0], end_point[0]],
            y=[origin[1], end_point[1]],
            z=[origin[2], end_point[2]],
            mode='lines',
            line=dict(color=colors[i], width=5),
            name=f'{name_prefix}_{names[i]}',
            showlegend=True
        ))

def visualize_world_debug(joints, head_pos, head_rot, cam_pos, cam_rot, output_path):
    """
    Visualize everything in World Frame.
    """
    fig = go.Figure()
    
    # 1. Joints
    fig.add_trace(go.Scatter3d(
        x=joints[:, 0],
        y=joints[:, 1],
        z=joints[:, 2],
        mode='markers',
        marker=dict(size=3, color='gray'),
        name='Joints'
    ))
    
    # 2. Head Position
    fig.add_trace(go.Scatter3d(
        x=[head_pos[0]],
        y=[head_pos[1]],
        z=[head_pos[2]],
        mode='markers',
        marker=dict(size=6, color='orange'),
        name='Head Pos'
    ))
    
    # 3. Head Axes
    add_axis_trace(fig, head_pos, head_rot, scale=0.2, name_prefix='Head')
    
    # 4. Camera Position
    fig.add_trace(go.Scatter3d(
        x=[cam_pos[0]],
        y=[cam_pos[1]],
        z=[cam_pos[2]],
        mode='markers',
        marker=dict(size=6, color='purple'),
        name='Camera Pos'
    ))
    
    # 5. Camera Axes
    add_axis_trace(fig, cam_pos, cam_rot, scale=0.2, name_prefix='Cam')
    
    # Layout
    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        ),
        title='Debug Ego Orientation (World Frame)'
    )
    
    fig.write_html(output_path)
    print(f"Saved World Debug visualization to {output_path}")

def visualize_2d_projection(joints_2d, img_path, output_path):
    # Load image
    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to load image: {img_path}")
        return
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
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

def process_sample(img_path, smplx_dir, smplx_model_dir, output_dir):
    filename = os.path.basename(img_path)
    
    # Parse filename
    try:
        parts = filename.replace('.png', '').split('_')
        seq_num = parts[1]
        frame_num = parts[3]
    except:
        print(f"Failed to parse {filename}")
        return
        
    print(f"Processing {filename}")
    
    # Load NPZ
    npz_path = os.path.join(smplx_dir, f"seq_{seq_num}.npz")
    if not os.path.exists(npz_path):
        print(f"NPZ not found: {npz_path}")
        return
        
    data = np.load(npz_path, allow_pickle=True)
    gender = str(data['gender'])
    
    # Load Model
    model = load_smplx_model(smplx_model_dir, gender)
    
    # Prepare Params
    frame_idx = int(frame_num)
    pose = data['poses'][frame_idx]
    beta = data['betas']
    if len(beta.shape) == 2: beta = beta[0]
    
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
    
    # Forward
    with torch.no_grad():
        output = model(**torch_params)
        joints = output.joints[0].numpy() # (127, 3)
    
    # 1. Compute Head Rotation
    R_head = get_head_rotation_matrix(body_pose, global_orient=global_orient[0])
    
    # 2. Get Head Position
    head_pos = joints[15]
    
    # 3. Compute Camera Extrinsics
    R_w2c, T_w2c = compute_ego_camera_extrinsics(head_pos.reshape(1, 3), R_head.reshape(1, 3, 3))
    
    R_w2c = R_w2c[0] # (3, 3)
    T_w2c = T_w2c[0] # (3,)
    
    # R_c2w = R_w2c.T
    R_c2w = R_w2c.T
    
    # Cam Pos in World
    cam_pos = -np.dot(R_c2w, T_w2c)
    
    # 4. Visualize World Debug
    fig = go.Figure()
    
    # 1. Joints
    fig.add_trace(go.Scatter3d(
        x=joints[:, 0],
        y=joints[:, 1],
        z=joints[:, 2],
        mode='markers',
        marker=dict(size=3, color='gray'),
        name='Joints'
    ))
    
    # 2. Head Position
    fig.add_trace(go.Scatter3d(
        x=[head_pos[0]],
        y=[head_pos[1]],
        z=[head_pos[2]],
        mode='markers',
        marker=dict(size=6, color='orange'),
        name='Head Pos'
    ))
    
    # 3. Head Axes
    add_axis_trace(fig, head_pos, R_head, scale=0.2, name_prefix='Head')
    
    # 4. Camera Position
    fig.add_trace(go.Scatter3d(
        x=[cam_pos[0]],
        y=[cam_pos[1]],
        z=[cam_pos[2]],
        mode='markers',
        marker=dict(size=6, color='purple'),
        name='Camera Pos'
    ))
    
    # 5. Camera Axes
    add_axis_trace(fig, cam_pos, R_c2w, scale=0.2, name_prefix='Cam')
    
    # Layout
    fig.update_layout(
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data'
        ),
        title=f'Debug Ego Orientation (World Frame) - {filename}'
    )
    
    fig.write_html(os.path.join(output_dir, f"{seq_num}_{frame_num}_world_debug.html"))
    
    # 5. Project and Visualize 2D (Fisheye)
    joints_cam = np.dot(joints, R_w2c.T) + T_w2c
    img = cv2.imread(img_path)
    img_h, img_w = img.shape[:2]
    
    # Use Fisheye Projection
    joints_2d = project_fisheye_ego(joints_cam, img_w=img_w, img_h=img_h)
    
    visualize_2d_projection(joints_2d, img_path, os.path.join(output_dir, f"{seq_num}_{frame_num}_2d_fisheye.png"))

def main():
    # Config
    pov_img_dir = '/home/boyang_intern/images/highbmi_5000/highbmi_image_ego'
    smplx_dir = '/home/boyang_intern/images/highbmi_5000/highbmi_image_gt_npz'
    smplx_model_dir = '/home/boyang_intern/VR_fullbody/human_models'
    output_dir = 'output/ego_debug_vis'
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all images
    pov_images = sorted(glob.glob(os.path.join(pov_img_dir, '*.png')))
    if not pov_images:
        print("No images found.")
        return
    
    # Select 5 random images
    import random
    random.seed(42)
    selected_images = random.sample(pov_images, min(5, len(pov_images)))
    
    for img_path in selected_images:
        process_sample(img_path, smplx_dir, smplx_model_dir, output_dir)

if __name__ == '__main__':
    main()
