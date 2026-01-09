#!/usr/bin/env python3
"""
Visualize Vertex Density for Occlusion Analysis
"""

import os
import sys
import cv2
import torch
import pickle
import random
import argparse
import numpy as np
import plotly.graph_objects as go
from pathlib import Path
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.dataset_preprocess.preprocess_bedlam_dual_with_bbox_with_dual_2D import (
    load_smplx_model, smplx_forward, 
    get_head_rotation_matrix, compute_ego_camera_extrinsics, project_fisheye_ego,
    compute_3rd_view_world_coords, world_to_camera_coords_3rd, project_camera_to_image_3rd,
    parse_csv_render_params, parse_yaw_from_csv, convert_yaw_to_global_orient_y,
    axis_angle_to_rotation_matrix, rotation_matrix_to_6d
)

def visualize_3d_vertices(joints, vertices, ratio, output_file):
    """Visualize 3D joints and a subset of vertices."""
    
    # Sample vertices
    num_verts = vertices.shape[0]
    num_sample = int(num_verts * ratio)
    indices = np.random.choice(num_verts, num_sample, replace=False)
    sampled_verts = vertices[indices]
    
    fig = go.Figure()
    
    # Vertices
    fig.add_trace(go.Scatter3d(
        x=sampled_verts[:, 0], y=sampled_verts[:, 1], z=sampled_verts[:, 2],
        mode='markers',
        marker=dict(size=2, color='gray', opacity=0.5),
        name=f'Vertices ({ratio*100}%)'
    ))
    
    # Joints
    fig.add_trace(go.Scatter3d(
        x=joints[:, 0], y=joints[:, 1], z=joints[:, 2],
        mode='markers',
        marker=dict(size=5, color='red'),
        name='Joints'
    ))
    
    fig.update_layout(
        title=f'3D Visualization (Vertex Ratio: {ratio})',
        scene=dict(aspectmode='data')
    )
    
    fig.write_html(output_file)
    print(f"Saved 3D visualization to {output_file}")

def visualize_2d_projection(img, joints_2d, verts_2d, ratio, output_file, label=""):
    """Visualize 2D projection of joints and vertices on image."""
    vis_img = img.copy()
    
    # Sample vertices
    num_verts = verts_2d.shape[0]
    num_sample = int(num_verts * ratio)
    indices = np.random.choice(num_verts, num_sample, replace=False)
    sampled_verts_2d = verts_2d[indices]
    
    # Draw vertices (small gray dots)
    for pt in sampled_verts_2d:
        if pt[0] >= 0 and pt[1] >= 0:
            cv2.circle(vis_img, (int(pt[0]), int(pt[1])), 1, (128, 128, 128), -1)
            
    # Draw joints (larger red dots)
    for pt in joints_2d:
        if pt[0] >= 0 and pt[1] >= 0:
            cv2.circle(vis_img, (int(pt[0]), int(pt[1])), 3, (0, 0, 255), -1)
            
    cv2.putText(vis_img, f"Ratio: {ratio} {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imwrite(output_file, vis_img)
    print(f"Saved 2D visualization to {output_file}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', type=str, required=True, help='Path to dataset PKL')
    parser.add_argument('--pov_img_dir', type=str, required=True)
    parser.add_argument('--third_img_dir', type=str, required=True)
    parser.add_argument('--smplx_dir', type=str, required=True)
    parser.add_argument('--smplx_model_dir', type=str, required=True)
    parser.add_argument('--csv_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='vis_vertex_density')
    parser.add_argument('--num_samples', type=int, default=3)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load Data
    print(f"Loading PKL: {args.pkl}")
    with open(args.pkl, 'rb') as f:
        data = pickle.load(f)
    data_list = data['data_list']
    
    # Load Render Params
    print(f"Loading CSV: {args.csv_path}")
    render_params = parse_csv_render_params(args.csv_path)
    
    # Load SMPLX Model
    print("Loading SMPLX model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Note: Only MALE and FEMALE models are available in the directory
    smplx_models = {
        'male': load_smplx_model(args.smplx_model_dir, 'male', device=device),
        'female': load_smplx_model(args.smplx_model_dir, 'female', device=device)
    }
    # Use female as fallback for neutral if needed, or handle error
    smplx_models['neutral'] = smplx_models['female']
    
    # Select Samples
    indices = random.sample(range(len(data_list)), args.num_samples)
    
    # Only use one ratio for offset testing to reduce clutter
    ratios = [0.1] 
    
    for idx in indices:
        sample = data_list[idx]
        print(f"\nProcessing sample {idx}...")
        
        # Load Images
        pov_path = os.path.join(args.pov_img_dir, sample['pov_img_path'])
        third_path = os.path.join(args.third_img_dir, sample['3rd_img_path'])
        pov_img = cv2.imread(pov_path)
        third_img = cv2.imread(third_path)
        
        if pov_img is None or third_img is None:
            print("Image not found, skipping.")
            continue
            
        # Load SMPLX Params
        rel_path = sample['pov_img_path']
        
        if '/' in rel_path:
            seq_name = rel_path.split('/')[0]
            frame_base = rel_path.split('/')[-1].replace('_ego.png', '')
        else:
            # Format: seq_XXXXXX_frame_XXXX_ego.png
            parts = rel_path.split('_')
            seq_name = f"{parts[0]}_{parts[1]}"
            frame_base = f"{parts[2]}_{parts[3]}" # frame_XXXX
            
        npz_path = os.path.join(args.smplx_dir, f"{seq_name}.npz")
        
        if not os.path.exists(npz_path):
            print(f"NPZ not found: {npz_path}")
            continue
            
        # Load the sequence NPZ
        seq_data = np.load(npz_path)
        
        # Base frame index from image filename
        base_frame_idx = int(frame_base.split('_')[-1])
        
        # Test offsets: -2, -1, 0, +1, +2 relative to the CURRENT fix (+1)
        # Current fix: GT = Image + 1
        # So we test GT = Image + 1 + offset
        # Offsets to test: -2, -1, 0, 1, 2
        
        offsets_to_test = [-2, -1, 0, 1, 2]
        
        for offset in offsets_to_test:
            # Calculate GT frame index
            # offset=0 corresponds to the current logic (+1)
            frame_idx = base_frame_idx + 1 + offset
            
            print(f"  Testing offset {offset} (GT Frame {frame_idx})")
            
            # Check bounds
            if 'poses' in seq_data:
                 num_frames = len(seq_data['poses'])
                 if frame_idx < 0 or frame_idx >= num_frames:
                     print(f"Frame index {frame_idx} out of bounds (max {num_frames}). Skipping.")
                     continue
            
            # Extract params for this frame
            smplx_params = {}
            
            # Priority:
            # 1. Load from 'poses' if available (contains body_pose, hand_pose, etc.)
            # 2. Overwrite 'global_orient' from 'global_ori' if available (more accurate)
            # 3. Load 'transl' from 'trans'
            
            if 'poses' in seq_data:
                full_pose = seq_data['poses'][frame_idx].astype(np.float32)
                smplx_params['global_orient'] = full_pose[0:3]
                smplx_params['body_pose'] = full_pose[3:66] # 21 joints * 3 = 63
                smplx_params['jaw_pose'] = full_pose[66:69]
                smplx_params['left_eye_pose'] = full_pose[69:72]
                smplx_params['right_eye_pose'] = full_pose[72:75]
                smplx_params['left_hand_pose'] = full_pose[75:120]
                smplx_params['right_hand_pose'] = full_pose[120:165]
            elif 'body_pose' in seq_data:
                smplx_params['body_pose'] = seq_data['body_pose'][frame_idx].astype(np.float32)
                # If poses not present, we must find global_orient elsewhere
            
            # Overwrite global_orient if global_ori exists (matches preprocess.py logic)
            if 'global_ori' in seq_data:
                smplx_params['global_orient'] = seq_data['global_ori'][frame_idx].astype(np.float32)
            elif 'global_orient' in seq_data:
                smplx_params['global_orient'] = seq_data['global_orient'][frame_idx].astype(np.float32)
                
            # 3. betas
            if 'betas' in seq_data:
                if seq_data['betas'].ndim == 2 and seq_data['betas'].shape[0] > 1:
                     smplx_params['betas'] = seq_data['betas'][frame_idx].astype(np.float32)
                elif seq_data['betas'].ndim == 2 and seq_data['betas'].shape[0] == 1:
                     smplx_params['betas'] = seq_data['betas'][0].astype(np.float32)
                else:
                     smplx_params['betas'] = seq_data['betas'].astype(np.float32)
                     
            # 4. transl
            if 'transl' in seq_data:
                smplx_params['transl'] = seq_data['transl'][frame_idx].astype(np.float32)
            elif 'trans' in seq_data:
                smplx_params['transl'] = seq_data['trans'][frame_idx].astype(np.float32)
            else:
                smplx_params['transl'] = np.zeros(3, dtype=np.float32)

            # Gender
            if 'gender' in seq_data:
                gender = str(seq_data['gender'])
            else:
                gender = 'neutral'
                
            model = smplx_models[gender]
            
            if 'global_orient' not in smplx_params:
                 if 'root_orient' in smplx_params:
                     smplx_params['global_orient'] = smplx_params['root_orient']
                 else:
                     print("global_orient missing!")
                     continue
                     
            # Get Yaw from render params
            if seq_name in render_params:
                init_yaw = render_params[seq_name]['yaw']
                init_pos = render_params[seq_name]['init_position']
                hfov = render_params[seq_name]['camera_hfov']
            else:
                print(f"Warning: Sequence {seq_name} not found in render params. Using default yaw 0.")
                init_yaw = 0.0
                init_pos = np.zeros(3)
                hfov = 90.0

            orig_global_orient = smplx_params['global_orient'] # (3,)
            yaw_rad = convert_yaw_to_global_orient_y(init_yaw)
            yaw_global_orient = np.array([0.0, yaw_rad, 0.0])
            
            R_orig = axis_angle_to_rotation_matrix(orig_global_orient)
            R_yaw = axis_angle_to_rotation_matrix(yaw_global_orient)
            R_combined = np.dot(R_yaw, R_orig)
            
            combined_global_orient, _ = cv2.Rodrigues(R_combined)
            combined_global_orient = combined_global_orient.flatten().astype(np.float32)
            
            smplx_params['global_orient'] = combined_global_orient
            
            joints_3d, vertices_3d = smplx_forward(model, smplx_params, device)
            
            # --- 2D Projection (Ego) ---
            # 1. Head Rotation
            body_pose = smplx_params['body_pose']
            head_rot_mat = get_head_rotation_matrix(body_pose, combined_global_orient)
            
            # 2. Head Position (Joint 15)
            head_pos = joints_3d[15]
            
            # 3. Camera Extrinsics
            R_w2c, T_w2c = compute_ego_camera_extrinsics(head_pos.reshape(1, 3), head_rot_mat.reshape(1, 3, 3))
            
            # Squeeze batch dimension
            R_w2c = R_w2c.squeeze(0) # (3, 3)
            T_w2c = T_w2c.squeeze(0) # (3,)
            
            # 4. Transform to Camera Frame
            joints_cam_ego = np.dot(joints_3d, R_w2c.T) + T_w2c
            verts_cam_ego = np.dot(vertices_3d, R_w2c.T) + T_w2c
            
            # 5. Project
            joints_2d_ego = project_fisheye_ego(joints_cam_ego)
            verts_2d_ego = project_fisheye_ego(verts_cam_ego)
            
            for r in ratios:
                out_2d = os.path.join(args.output_dir, f'sample_{idx}_ego_offset_{offset}.jpg')
                visualize_2d_projection(pov_img, joints_2d_ego, verts_2d_ego, r, out_2d, label=f"Offset {offset}")
                
            # --- 2D Projection (3rd) ---
            transl = smplx_params['transl']
            
            # Remove translation
            joints_local = joints_3d - transl
            vertices_local = vertices_3d - transl
            
            # Un-rotate
            joints_unrotated = np.dot(joints_local, R_yaw) + transl
            vertices_unrotated = np.dot(vertices_local, R_yaw) + transl
            
            # Now pass un-rotated joints and the ORIGINAL init_yaw
            joints_world_3rd = compute_3rd_view_world_coords(joints_unrotated, init_pos, init_yaw)
            verts_world_3rd = compute_3rd_view_world_coords(vertices_unrotated, init_pos, init_yaw)
            
            # 2. World to Camera
            camera_pos_3rd = np.array([0.0, 0.0, 1.00]) 
            joints_cam_3rd = world_to_camera_coords_3rd(joints_world_3rd, camera_pos_3rd)
            verts_cam_3rd = world_to_camera_coords_3rd(verts_world_3rd, camera_pos_3rd)
            
            # 3. Project
            joints_2d_3rd = project_camera_to_image_3rd(joints_cam_3rd, hfov)
            verts_2d_3rd = project_camera_to_image_3rd(verts_cam_3rd, hfov)
            
            for r in ratios:
                out_2d = os.path.join(args.output_dir, f'sample_{idx}_3rd_offset_{offset}.jpg')
                visualize_2d_projection(third_img, joints_2d_3rd, verts_2d_3rd, r, out_2d, label=f"Offset {offset}")

if __name__ == '__main__':
    main()
