#!/usr/bin/env python3
"""
Debug script to visualize Head Orientation and Ego-View Forward Vector.
"""

import os
import glob
import torch
import numpy as np
import smplx
import plotly.graph_objects as go
from scipy.spatial.transform import Rotation as R

def load_smplx_model(model_path, gender, device='cpu'):
    # Try to load specific file if it exists
    candidates = [
        os.path.join(model_path, "smplx", f"SMPLX_{gender.upper()}.npz"),
        os.path.join(model_path, f"SMPLX_{gender.upper()}.npz"),
    ]
    for path in candidates:
        if os.path.exists(path):
            print(f"Loading model from: {path}")
            return smplx.SMPLX(model_path=path, gender=gender, use_pca=False, batch_size=1).to(device)
    
    # Fallback
    return smplx.create(model_path, model_type='smplx', gender=gender, use_pca=False, batch_size=1).to(device)

def get_head_rotation_matrix(body_pose, global_orient=None):
    """
    Compute the global rotation matrix of the head joint (idx 15).
    Assumes standard SMPL topology.
    
    Chain: 0 (Pelvis) -> 3 (Spine1) -> 6 (Spine2) -> 9 (Spine3) -> 12 (Neck) -> 15 (Head)
    
    body_pose: (1, 63) or (1, 21, 3) - relative rotations for joints 1..21
    global_orient: (1, 3) - rotation for joint 0. If None, assumes Identity.
    """
    # Ensure inputs are numpy or torch
    if isinstance(body_pose, torch.Tensor):
        body_pose = body_pose.detach().cpu().numpy()
    if global_orient is not None and isinstance(global_orient, torch.Tensor):
        global_orient = global_orient.detach().cpu().numpy()
        
    # Reshape body_pose to (21, 3)
    body_pose = body_pose.reshape(-1, 3)
    
    # Indices in body_pose (Joint Index - 1)
    # Joint 3 -> Index 2
    # Joint 6 -> Index 5
    # Joint 9 -> Index 8
    # Joint 12 -> Index 11
    # Joint 15 -> Index 14
    chain_indices = [2, 5, 8, 11, 14]
    
    # Initialize with Root Rotation
    if global_orient is not None:
        current_rot = R.from_rotvec(global_orient.reshape(3)).as_matrix()
    else:
        current_rot = np.eye(3)
        
    # Multiply along the chain
    # R_global_child = R_global_parent * R_local_child
    for idx in chain_indices:
        local_rot_vec = body_pose[idx]
        local_rot_mat = R.from_rotvec(local_rot_vec).as_matrix()
        current_rot = np.dot(current_rot, local_rot_mat)
        
    return current_rot

def visualize_head_debug(joints, head_pos, head_rot, output_path):
    """
    Visualize body joints, head frame, and forward vector.
    """
    fig = go.Figure()
    
    # 1. Body Joints (Dots)
    fig.add_trace(go.Scatter3d(
        x=joints[:, 0], y=joints[:, 1], z=joints[:, 2],
        mode='markers',
        marker=dict(size=4, color='blue'),
        name='Body Joints'
    ))
    
    # 2. Head Position (Large Dot)
    fig.add_trace(go.Scatter3d(
        x=[head_pos[0]], y=[head_pos[1]], z=[head_pos[2]],
        mode='markers',
        marker=dict(size=8, color='red'),
        name='Head Joint'
    ))
    
    # 3. Head Orientation Axes (RGB = XYZ)
    axis_length = 0.2
    axes = np.eye(3) * axis_length
    # Transform axes by head rotation
    axes_transformed = np.dot(head_rot, axes.T).T # (3, 3)
    
    colors = ['red', 'green', 'blue']
    names = ['X (Right?)', 'Y (Up?)', 'Z (Forward?)']
    
    for i in range(3):
        end_point = head_pos + axes_transformed[i]
        fig.add_trace(go.Scatter3d(
            x=[head_pos[0], end_point[0]],
            y=[head_pos[1], end_point[1]],
            z=[head_pos[2], end_point[2]],
            mode='lines',
            line=dict(color=colors[i], width=5),
            name=f'Head {names[i]}'
        ))
        
    # 4. "Forward" Vector (0.3m in front)
    # Assuming Z is forward in SMPL head frame (need to verify)
    # If Z is forward, then forward_dir = head_rot[:, 2]
    # Let's visualize Z axis extended
    forward_dir = axes_transformed[2] / axis_length # Normalized Z
    forward_point = head_pos + forward_dir * 0.3
    
    fig.add_trace(go.Scatter3d(
        x=[head_pos[0], forward_point[0]],
        y=[head_pos[1], forward_point[1]],
        z=[head_pos[2], forward_point[2]],
        mode='lines',
        line=dict(color='cyan', width=3, dash='dash'),
        name='Proposed Forward (0.3m)'
    ))
    
    # Layout
    fig.update_layout(
        scene=dict(
            aspectmode='data',
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z'
        ),
        title='Head Orientation Debug (Global Orient = 0)',
        height=800,
        width=1000
    )
    
    fig.write_html(output_path)
    print(f"Saved visualization to {output_path}")

def main():
    # Config
    data_root = '/home/boyang_intern/images/gendered_ground_truth'
    model_dir = '/home/boyang_intern/VR_fullbody/human_models'
    output_dir = 'output/debug_ego_head'
    os.makedirs(output_dir, exist_ok=True)
    
    # Load Models
    models = {}
    for gender in ['male', 'female']:
        try:
            models[gender] = load_smplx_model(model_dir, gender)
            print(f"Loaded {gender} model")
        except Exception as e:
            print(f"Failed to load {gender}: {e}")
            
    # Find samples
    npz_files = glob.glob(os.path.join(data_root, '**', '*.npz'), recursive=True)
    if not npz_files:
        print("No .npz files found!")
        return
        
    # Process a few samples
    num_samples = 5
    for i in range(num_samples):
        npz_path = npz_files[i]
        print(f"Processing {npz_path}...")
        
        # Load data
        data = np.load(npz_path)
        
        # Determine gender from data if possible
        if 'gender' in data:
            gender_bytes = data['gender']
            # Handle numpy string/bytes
            if isinstance(gender_bytes, np.ndarray):
                gender = str(gender_bytes)
            else:
                gender = str(gender_bytes)
            
            if 'female' in gender:
                gender = 'female'
            elif 'male' in gender:
                gender = 'male'
            else:
                # Fallback to path
                if 'female' in npz_path:
                    gender = 'female'
                elif 'male' in npz_path:
                    gender = 'male'
                else:
                    print(f"Could not determine gender for {npz_path}")
                    continue
        else:
             # Fallback to path
            if 'female' in npz_path:
                gender = 'female'
            elif 'male' in npz_path:
                gender = 'male'
            else:
                print(f"Could not determine gender for {npz_path}")
                continue
            
        if gender not in models:
            print(f"Model for {gender} not loaded")
            continue

        # Random frame
        n_frames = data['poses'].shape[0]
        frame_idx = np.random.randint(0, n_frames)
        
        poses = data['poses'][frame_idx]
        betas = data['betas'][:10]
        
        # Extract params
        # We set global_orient to 0 as requested
        global_orient = np.zeros(3, dtype=np.float32)
        body_pose = poses[3:66]
        
        # Run SMPLX
        model = models[gender]
        torch_params = {
            'betas': torch.tensor(betas, dtype=torch.float32).unsqueeze(0),
            'global_orient': torch.tensor(global_orient, dtype=torch.float32).unsqueeze(0),
            'body_pose': torch.tensor(body_pose, dtype=torch.float32).unsqueeze(0),
            'transl': torch.zeros(1, 3), # Zero translation
            # Add other params if needed to avoid errors, but defaults are usually fine
        }
        
        with torch.no_grad():
            output = model(**torch_params)
            joints = output.joints[0].numpy()
            
        # Get Head Info
        head_idx = 15
        head_pos = joints[head_idx]
        
        # Compute Head Rotation
        head_rot = get_head_rotation_matrix(body_pose, global_orient=None)
        
        # Verify Forward Direction
        # Check if Eyes/Jaw are in the +Z direction of the Head Frame
        # Indices: Head=15, Jaw=22, L_Eye=23, R_Eye=24
        # Note: These indices are for the full SMPLX joints output (127 joints)
        # But we need to be careful if we are using the first 25 joints.
        # output.joints has 127 joints.
        
        jaw_pos = joints[22]
        leye_pos = joints[23]
        reye_pos = joints[24]
        
        # Vectors relative to head
        vec_jaw = jaw_pos - head_pos
        vec_leye = leye_pos - head_pos
        vec_reye = reye_pos - head_pos
        
        # Head Axes
        head_x = head_rot[:, 0]
        head_y = head_rot[:, 1]
        head_z = head_rot[:, 2]
        
        print(f"  Head Z-axis (Forward?) check:")
        print(f"    Jaw dot Z: {np.dot(vec_jaw, head_z):.4f}")
        print(f"    L_Eye dot Z: {np.dot(vec_leye, head_z):.4f}")
        print(f"    R_Eye dot Z: {np.dot(vec_reye, head_z):.4f}")
        
        # Also check Y (Up?)
        print(f"  Head Y-axis (Up?) check:")
        print(f"    Jaw dot Y: {np.dot(vec_jaw, head_y):.4f}")
        print(f"    L_Eye dot Y: {np.dot(vec_leye, head_y):.4f}")
        
        # Visualize
        out_name = f"sample_{i}_{gender}.html"
        visualize_head_debug(joints, head_pos, head_rot, os.path.join(output_dir, out_name))

if __name__ == '__main__':
    main()
